// The memory-safety harness module.
//
// It is a QA-only module: it is never published, it depends on the library
// module of the repository through the `qa/moon.work` workspace, and it
// links the sanitizer runtime from `riantr/LunaSanitizer`.
name = "riantr/moonbit_causalnex-memsafety"

version = "0.1.0"

import {
  "riantr/moonbit_causalnex@0.1.0",
  "riantr/LunaSanitizer@0.1.4",
}
