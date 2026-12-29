/* accel_capture.h - record the on-board accelerometer of the STM32F407G-DISC1
 * into RAM. The PC starts a recording and reads it back over SWD, so no UART
 * or extra wiring is needed. Host side: scripts/record_accel.py */
#ifndef ACCEL_CAPTURE_H
#define ACCEL_CAPTURE_H

#include <stdint.h>

#define ACC_CAP_MAGIC   0xACCE1501u
#define ACC_CAP_SAMPLES 12800u          /* 8 s at 1600 Hz, 76.8 KB */

enum { ACC_BOOT = 0, ACC_IDLE = 1, ACC_CAPTURING = 2, ACC_DONE = 3,
       ACC_ERR_SENSOR = 0xE1, ACC_ERR_TIMEOUT = 0xE2 };

/* Header fields are 32-bit words: record_accel.py reads them by position. */
typedef struct {
  uint32_t magic;
  uint32_t state;
  uint32_t who_am_i;      /* 0x3F LIS3DSH, 0x3B LIS302DL */
  uint32_t nominal_hz;
  uint32_t ug_per_lsb;    /* micro-g per count */
  uint32_t n_samples;
  uint32_t overruns;      /* samples the sensor overwrote before we read them */
  uint32_t cycles;        /* core cycles between the first and the last sample */
  uint32_t core_hz;
  uint32_t request;       /* PC writes a new number to start a recording */
  uint32_t served;        /* last request that was handled */
  int16_t  data[ACC_CAP_SAMPLES][3];
} accel_capture_t;

extern volatile accel_capture_t accel_cap;

void Accel_Init(void);
void Accel_Process(void);
int32_t Accel_Window(float *out, uint32_t n);

#endif
