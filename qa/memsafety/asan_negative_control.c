// A negative control for the native AddressSanitizer run.
//
// It writes one byte past the end of a heap block.  A working AddressSanitizer
// runtime stops the process with a heap-buffer-overflow report; a broken one
// lets the write through.  The script that builds this file treats the report
// as the proof that the instrumentation is really in the binary.

#include <stdio.h>
#include <stdlib.h>

int main(void) {
  char *block = (char *)malloc(16);
  if (block == NULL) {
    return 2;
  }
  block[16] = 'X'; /* one byte past the end of the block */
  free(block);
  printf("no report\n");
  return 1;
}
