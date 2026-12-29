/* fan_monitor.h - run the fan network on the on-board accelerometer.
 * The PC reads fan_mon over SWD (scripts/fan_monitor.py). */
#ifndef FAN_MONITOR_H
#define FAN_MONITOR_H

#include <stdint.h>

#define FAN_MAGIC        0xFA4E0001u
#define FAN_WINDOW       1024u          /* samples, 0.6 s */
#define FAN_CLASSES      3u
#define FAN_AVERAGE      8u             /* windows, about 5 s */
#define FAN_TEST_WINDOWS 12u

enum { FAN_BOOT = 0, FAN_RUNNING = 1, FAN_ERR_CREATE = 0xE1, FAN_ERR_INIT = 0xE2,
       FAN_ERR_RUN = 0xE3, FAN_ERR_SENSOR = 0xE4 };

/* 32-bit words: fan_monitor.py reads them by position. */
typedef struct {
  uint32_t magic;
  uint32_t state;
  uint32_t windows;                     /* windows classified since start */
  uint32_t result;                      /* 0 normal, 1 unbalanced, 2 outlet blocked */
  uint32_t run_cycles;                  /* core cycles of one inference */
  uint32_t core_hz;
  uint32_t lost;                        /* samples lost since start */
  uint32_t test_request;                /* PC: classify the recording in accel_cap */
  uint32_t test_served;
  uint32_t test_windows;
  float    now[FAN_CLASSES];            /* last window */
  float    mean[FAN_CLASSES];           /* mean of the last FAN_AVERAGE windows */
  float    test[FAN_TEST_WINDOWS][FAN_CLASSES];
} fan_monitor_t;

extern volatile fan_monitor_t fan_mon;

void Fan_Init(void);
void Fan_Process(void);

#endif
