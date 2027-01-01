# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

import inspect
import re
import sys
from enum import Enum, IntEnum
from pathlib import Path

from mypy.stubdoc import ArgSig, FunctionSig
from mypy.stubgenc import InspectionStubGenerator
from mypy.stubutil import FunctionContext
from mypy.util import quote_docstring

# Cython's embedsignature directive prepends a one-line signature to docstrings:
# "name(args) -> type" for functions and "name: type" for properties.
_EMBEDDED_SIGNATURE = re.compile(r"\w+(?:\(.*\)(?: -> .*)?|: (?P<type>.+))(?:\n\n?|\Z)")


def _split_embedded_signature(docstring):
    """Return (property type or None, docstring without the signature line)."""
    match = _EMBEDDED_SIGNATURE.match(docstring or "")
    if match is None:
        return None, docstring

    # Cython dedents the docstring it embeds into, which drops or leaves trailing
    # whitespace depending on the original. Put a multi-line docstring's closing
    # quotes on their own line.
    docstring = docstring[match.end() :].rstrip()
    if "\n" in docstring:
        docstring += "\n"
    return match.group("type"), docstring or None


def _is_cython_function(value):
    return type(value).__name__ == "cython_function_or_method"


def _annotation(value):
    return None if value is inspect.Signature.empty else inspect.formatannotation(value)


class CythonStubGenerator(InspectionStubGenerator):
    """Use Python signature metadata for Cython functions exposed by stubgen."""

    def is_skipped_attribute(self, name):
        # These implementation details can reference the Cython build version.
        return name in {
            "__pyx_capi__",
            "__pyx_vtable__",
            "__reduce_cython__",
            "__setstate_cython__",
            "__test__",
        } or super().is_skipped_attribute(name)

    def is_function(self, value):
        return _is_cython_function(value) or super().is_function(value)

    def get_sig_generators(self):
        # Signatures come from get_default_function_sig(), which reads the
        # annotations Cython keeps on functions. The signatures embedded in
        # docstrings are the same text without the import information.
        return []

    def _indent_docstring(self, docstring):
        # An empty result is falsy, so stubgen writes `...` instead of a docstring.
        _, docstring = _split_embedded_signature(docstring)
        return super()._indent_docstring(docstring) if docstring else ""

    def generate_property_stub(
        self,
        name,
        raw_obj,
        obj,
        static_properties,
        rw_properties,
        ro_properties,
        class_info=None,
    ):
        prop_type, docstring = _split_embedded_signature(raw_obj.__doc__)
        if prop_type is None:
            return super().generate_property_stub(
                name,
                raw_obj,
                obj,
                static_properties,
                rw_properties,
                ro_properties,
                class_info,
            )

        # Only `@property def` gets an embedded type, and nanoarrow defines no
        # setters, so these properties are read-only.
        ctx = FunctionContext(
            self.module_name,
            name,
            docstring=docstring,
            class_info=class_info,
        )
        if self.is_private_name(name, ctx.fullname) or self.is_not_in_all(name):
            return

        self.record_name(name)
        sig = FunctionSig(
            name,
            [ArgSig("self")],
            self.strip_or_import(prop_type),
            docstring=self._indent_docstring(docstring) if docstring else None,
        )
        ro_properties.append(f"{self._indent}@property")
        ro_properties.append(
            sig.format_sig(
                indent=self._indent, include_docstrings=self._include_docstrings
            )
        )

    def generate_class_stub(self, class_name, cls, output, parent_class=None):
        if not issubclass(cls, Enum):
            return super().generate_class_stub(class_name, cls, output, parent_class)

        # Enum members are assignments in stubs, and Cython can add private bases.
        self.record_name(class_name)
        base = self.add_name(
            "enum.IntEnum" if issubclass(cls, IntEnum) else "enum.Enum"
        )
        output.append(f"{self._indent}class {class_name}({base}):")
        if cls.__doc__:
            doc = quote_docstring(self._indent_docstring(cls.__doc__))
            output.append(f"{self._indent}    {doc}")
        output.extend(
            f"{self._indent}    {name} = {member.value!r}"
            for name, member in cls.__members__.items()
        )

    def get_default_function_sig(self, func, ctx):
        if not _is_cython_function(func):
            return super().get_default_function_sig(func, ctx)
        try:
            sig = inspect.signature(func)
        except (TypeError, ValueError):
            return super().get_default_function_sig(func, ctx)

        args = []
        previous = None
        for param in sig.parameters.values():
            kind = param.kind
            if previous is param.POSITIONAL_ONLY and kind is not previous:
                args.append(ArgSig("/"))
            if kind is param.KEYWORD_ONLY and previous not in (
                param.KEYWORD_ONLY,
                param.VAR_POSITIONAL,
            ):
                args.append(ArgSig("*"))

            prefix = {param.VAR_POSITIONAL: "*", param.VAR_KEYWORD: "**"}.get(kind, "")
            args.append(
                ArgSig(
                    prefix + param.name,
                    _annotation(param.annotation),
                    default=param.default is not param.empty,
                )
            )
            previous = kind

        if previous is inspect.Parameter.POSITIONAL_ONLY:
            args.append(ArgSig("/"))
        return FunctionSig(ctx.name, args, _annotation(sig.return_annotation))


# C imports are not visible to stubgen's Python import inspection, so list the
# cimported names that appear in each module's annotations.
_CIMPORTS = {
    "nanoarrow._array": {
        "nanoarrow._buffer": ["CBufferView"],
        "nanoarrow._schema": ["CLayout", "CSchema"],
    },
    "nanoarrow._array_stream": {
        "nanoarrow._array": ["CArray"],
        "nanoarrow._schema": ["CSchema"],
    },
    "nanoarrow._buffer": {"nanoarrow._device": ["Device"]},
}


def main(output_dir, modules):
    for module in modules:
        generator = CythonStubGenerator(module, modules, include_docstrings=True)
        generator.known_imports.update(_CIMPORTS.get(module, {}))
        generator.generate_module()
        path = output_dir / f"{module.rsplit('.', 1)[1]}.pyi"
        path.write_text(generator.output(), encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2:])
