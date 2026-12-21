.. Licensed to the Apache Software Foundation (ASF) under one
.. or more contributor license agreements.  See the NOTICE file
.. distributed with this work for additional information
.. regarding copyright ownership.  The ASF licenses this file
.. to you under the Apache License, Version 2.0 (the
.. "License"); you may not use this file except in compliance
.. with the License.  You may obtain a copy of the License at

..   http://www.apache.org/licenses/LICENSE-2.0

.. Unless required by applicable law or agreed to in writing,
.. software distributed under the License is distributed on an
.. "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
.. KIND, either express or implied.  See the License for the
.. specific language governing permissions and limitations
.. under the License.

Device Extension Reference
==========================

The nanoarrow device extension provides C and C++ helpers for the
`Arrow C Device Data Interface <https://arrow.apache.org/docs/format/CDeviceDataInterface.html>`__.
See :doc:`../getting-started/device` for build instructions, core concepts, and
usage examples.

C API
-----

.. doxygengroup:: nanoarrow_device
   :project: nanoarrow_c
   :members:

CUDA Device
-----------

.. doxygengroup:: nanoarrow_device_cuda
   :project: nanoarrow_c
   :members:

Apple Metal Device
------------------

.. doxygengroup:: nanoarrow_device_metal
   :project: nanoarrow_c
   :members:

C++ Helpers
-----------

.. doxygengroup:: nanoarrow_device_hpp-unique
   :project: nanoarrow_c
   :members:

Arrow C Device Interface
------------------------

.. doxygengroup:: nanoarrow_device-arrow-cdata
   :project: nanoarrow_c
   :members:
   :undoc-members:
