#include "main.h"
#include "accel_capture.h"

extern SPI_HandleTypeDef hspi1;
volatile accel_capture_t accel_cap;

#define REG_WHO_AM_I 0x0Fu
#define REG_STATUS   0x27u
#define REG_OUT      0x28u
#define ST_ZYXDA     0x08u
#define ST_ZYXOR     0x80u
#define ID_LIS3DSH   0x3Fu
#define ID_LIS302DL  0x3Bu

static void cs(GPIO_PinState s) { HAL_GPIO_WritePin(CS_I2C_SPI_GPIO_Port, CS_I2C_SPI_Pin, s); }

static uint8_t reg_read(uint8_t reg)
{
  uint8_t tx[2] = {(uint8_t)(reg | 0x80u), 0}, rx[2] = {0, 0};
  cs(GPIO_PIN_RESET);
  HAL_SPI_TransmitReceive(&hspi1, tx, rx, 2, 10);
  cs(GPIO_PIN_SET);
  return rx[1];
}

static void reg_write(uint8_t reg, uint8_t val)
{
  uint8_t tx[2] = {reg, val};
  cs(GPIO_PIN_RESET);
  HAL_SPI_Transmit(&hspi1, tx, 2, 10);
  cs(GPIO_PIN_SET);
}

static void read_xyz(int16_t v[3])
{
  if (accel_cap.who_am_i == ID_LIS3DSH) {       /* 16-bit, address auto-increment */
    uint8_t tx[7] = {REG_OUT | 0x80u}, rx[7] = {0};
    cs(GPIO_PIN_RESET);
    HAL_SPI_TransmitReceive(&hspi1, tx, rx, 7, 10);
    cs(GPIO_PIN_SET);
    for (int i = 0; i < 3; i++)
      v[i] = (int16_t)((uint16_t)rx[1 + 2 * i] | ((uint16_t)rx[2 + 2 * i] << 8));
  } else {                                      /* LIS302DL: 8-bit registers */
    v[0] = (int8_t)reg_read(0x29u);
    v[1] = (int8_t)reg_read(0x2Bu);
    v[2] = (int8_t)reg_read(0x2Du);
  }
}

void Accel_Init(void)
{
  cs(GPIO_PIN_SET);                             /* CubeMX leaves CS low */
  /* CubeMX sets SPI1 to 42 MHz; the sensor allows 10 MHz. /16 = 5.25 MHz. */
  __HAL_SPI_DISABLE(&hspi1);
  hspi1.Init.BaudRatePrescaler = SPI_BAUDRATEPRESCALER_16;
  if (HAL_SPI_Init(&hspi1) != HAL_OK) Error_Handler();
  HAL_Delay(20);

  CoreDebug->DEMCR |= CoreDebug_DEMCR_TRCENA_Msk;
  DWT->CYCCNT = 0;
  DWT->CTRL |= DWT_CTRL_CYCCNTENA_Msk;

  accel_cap.core_hz = SystemCoreClock;
  accel_cap.who_am_i = reg_read(REG_WHO_AM_I);
  if (accel_cap.who_am_i == ID_LIS3DSH) {
    reg_write(0x25u, 0x10u);                    /* CTRL_REG6: address auto-increment */
    reg_write(0x24u, 0x00u);                    /* CTRL_REG5: 800 Hz filter, +-2 g */
    reg_write(0x20u, 0x9Fu);                    /* CTRL_REG4: 1600 Hz, BDU, X Y Z on */
    accel_cap.nominal_hz = 1600u;
    accel_cap.ug_per_lsb = 60u;
    accel_cap.state = ACC_IDLE;
  } else if (accel_cap.who_am_i == ID_LIS302DL) {
    reg_write(0x20u, 0xC7u);                    /* CTRL_REG1: 400 Hz, power on, +-2 g */
    accel_cap.nominal_hz = 400u;
    accel_cap.ug_per_lsb = 18000u;
    accel_cap.state = ACC_IDLE;
  } else {
    accel_cap.state = ACC_ERR_SENSOR;
    HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, GPIO_PIN_SET);
  }
  HAL_Delay(100);
  accel_cap.magic = ACC_CAP_MAGIC;
}

static uint8_t wait_sample(uint32_t timeout_ms)
{
  uint32_t t0 = HAL_GetTick();
  uint8_t st;
  while (!((st = reg_read(REG_STATUS)) & ST_ZYXDA))
    if (HAL_GetTick() - t0 > timeout_ms) return 0;
  return st;
}

/* Reads n samples as counts, x y z x y z ... Used by fan_monitor.c.
 * Returns the number of lost samples, or -1 if the sensor stops. */
int32_t Accel_Window(float *out, uint32_t n)
{
  int16_t v[3];
  int32_t lost = 0;
  if (accel_cap.state == ACC_ERR_SENSOR) return -1;
  read_xyz(v);                                  /* clear old data and the overrun flag */
  for (uint32_t i = 0; i < n; i++) {
    uint8_t st = wait_sample(100);
    if (!st) return -1;
    if (i && (st & ST_ZYXOR)) lost++;
    read_xyz(v);
    for (int k = 0; k < 3; k++) *out++ = (float)v[k];
  }
  return lost;
}

/* Call it in while (1). Blocks while it records. */
void Accel_Process(void)
{
  uint32_t req = accel_cap.request;
  int16_t v[3];
  if (req == accel_cap.served || accel_cap.state == ACC_ERR_SENSOR) return;

  accel_cap.state = ACC_CAPTURING;
  accel_cap.n_samples = 0;
  accel_cap.overruns = 0;
  HAL_GPIO_WritePin(LD4_GPIO_Port, LD4_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_SET);

  uint32_t limit = accel_cap.nominal_hz == 400u ? 3200u : ACC_CAP_SAMPLES;  /* 8 s */
  read_xyz(v);                                  /* clear old data and the overrun flag */
  uint32_t first = 0, last = 0;
  accel_cap.state = ACC_CAPTURING;
  for (uint32_t i = 0; i < limit; i++) {
    uint8_t st = wait_sample(100);
    if (!st) { accel_cap.state = ACC_ERR_TIMEOUT; break; }
    last = DWT->CYCCNT;
    if (i == 0) first = last;
    else if (st & ST_ZYXOR) accel_cap.overruns++;
    read_xyz(v);
    accel_cap.data[i][0] = v[0];
    accel_cap.data[i][1] = v[1];
    accel_cap.data[i][2] = v[2];
    accel_cap.n_samples = i + 1;
  }
  accel_cap.cycles = last - first;
  if (accel_cap.state == ACC_CAPTURING) accel_cap.state = ACC_DONE;
  accel_cap.served = req;
  HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, GPIO_PIN_RESET);
  HAL_GPIO_WritePin(LD4_GPIO_Port, LD4_Pin, GPIO_PIN_SET);
}
