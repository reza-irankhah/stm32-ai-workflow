#include "main.h"
#include "accel_capture.h"
#include "fan_monitor.h"
#include "network.h"
#include "network_data.h"

#if AI_NETWORK_IN_1_SIZE != FAN_WINDOW * 3 || AI_NETWORK_OUT_1_SIZE != FAN_CLASSES
#error "the network does not match fan_monitor.h"
#endif

#define MG_PER_COUNT 0.06f              /* LIS3DSH, +-2 g */
#define SCALE_MG     50.0f              /* the same as in train_fan_model.py */

volatile fan_monitor_t fan_mon;

static ai_handle net = AI_HANDLE_NULL;
AI_ALIGNED(8) static ai_u8 activations[AI_NETWORK_DATA_ACTIVATIONS_SIZE];
static ai_buffer *in, *out;             /* both buffers are inside activations */
static float history[FAN_AVERAGE][FAN_CLASSES];

/* x = counts, 1024 x 3. Remove the mean of each axis and scale, like in training. */
static void prepare(float *x)
{
  for (uint32_t k = 0; k < 3; k++) {
    int32_t sum = 0;
    for (uint32_t i = 0; i < FAN_WINDOW; i++) sum += (int32_t)x[3 * i + k];
    float mean = (float)sum / (float)FAN_WINDOW;
    for (uint32_t i = 0; i < FAN_WINDOW; i++)
      x[3 * i + k] = (x[3 * i + k] - mean) * (MG_PER_COUNT / SCALE_MG);
  }
}

static int classify(volatile float *p)
{
  prepare((float *)in[0].data);
  uint32_t t0 = DWT->CYCCNT;
  if (ai_network_run(net, in, out) != 1) { fan_mon.state = FAN_ERR_RUN; return 0; }
  fan_mon.run_cycles = DWT->CYCCNT - t0;
  for (uint32_t c = 0; c < FAN_CLASSES; c++) p[c] = ((float *)out[0].data)[c];
  return 1;
}

static void leds(uint32_t result)
{
  HAL_GPIO_WritePin(LD4_GPIO_Port, LD4_Pin, result == 0 ? GPIO_PIN_SET : GPIO_PIN_RESET);  /* green: normal */
  HAL_GPIO_WritePin(LD3_GPIO_Port, LD3_Pin, result == 1 ? GPIO_PIN_SET : GPIO_PIN_RESET);  /* orange: unbalanced */
  HAL_GPIO_WritePin(LD5_GPIO_Port, LD5_Pin, result == 2 ? GPIO_PIN_SET : GPIO_PIN_RESET);  /* red: outlet blocked */
}

void Fan_Init(void)                     /* after Accel_Init(), which starts DWT->CYCCNT */
{
  ai_network_params params;
  __HAL_RCC_CRC_CLK_ENABLE();           /* the ST library uses the CRC unit */
  fan_mon.core_hz = SystemCoreClock;
  if (ai_network_create(&net, AI_NETWORK_DATA_CONFIG).type != AI_ERROR_NONE) {
    fan_mon.state = FAN_ERR_CREATE;
  } else {
    ai_network_data_params_get(&params);
    AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, 0, AI_HANDLE_PTR(activations));
    if (!ai_network_init(net, &params)) {
      fan_mon.state = FAN_ERR_INIT;
    } else {
      in = ai_network_inputs_get(net, NULL);
      out = ai_network_outputs_get(net, NULL);
      fan_mon.state = (in && out && in[0].data && out[0].data) ? FAN_RUNNING : FAN_ERR_INIT;
    }
  }
  if (accel_cap.state == ACC_ERR_SENSOR) fan_mon.state = FAN_ERR_SENSOR;
  fan_mon.magic = FAN_MAGIC;
}

/* The PC recorded 8 s with accel_capture: classify the same samples, so that the
 * board and the PC can be compared number by number. */
static void test(void)
{
  uint32_t n = accel_cap.n_samples / FAN_WINDOW, req = fan_mon.test_request;
  if (n > FAN_TEST_WINDOWS) n = FAN_TEST_WINDOWS;
  for (uint32_t w = 0; w < n; w++) {
    float *x = (float *)in[0].data;
    for (uint32_t i = 0; i < FAN_WINDOW; i++)
      for (uint32_t k = 0; k < 3; k++) *x++ = (float)accel_cap.data[w * FAN_WINDOW + i][k];
    if (!classify(fan_mon.test[w])) return;
  }
  fan_mon.test_windows = n;
  fan_mon.test_served = req;
}

/* Call it in while (1), after Accel_Process(). One call takes about 0.6 s. */
void Fan_Process(void)
{
  float p[FAN_CLASSES];
  if (fan_mon.state != FAN_RUNNING) {
    HAL_GPIO_TogglePin(LD5_GPIO_Port, LD5_Pin);     /* red blinks fast: error */
    HAL_Delay(100);
    return;
  }
  if (fan_mon.test_request != fan_mon.test_served) { test(); return; }

  int32_t lost = Accel_Window((float *)in[0].data, FAN_WINDOW);
  if (lost < 0) { fan_mon.state = FAN_ERR_SENSOR; return; }
  fan_mon.lost += (uint32_t)lost;
  if (!classify(p)) return;

  uint32_t slot = fan_mon.windows % FAN_AVERAGE, best = 0;
  uint32_t n = fan_mon.windows + 1 < FAN_AVERAGE ? fan_mon.windows + 1 : FAN_AVERAGE;
  float mean[FAN_CLASSES];
  for (uint32_t c = 0; c < FAN_CLASSES; c++) {
    history[slot][c] = p[c];
    mean[c] = 0;
    for (uint32_t w = 0; w < n; w++) mean[c] += history[w][c] / (float)n;
    if (mean[c] > mean[best]) best = c;
    fan_mon.now[c] = p[c];
    fan_mon.mean[c] = mean[c];
  }
  fan_mon.result = best;
  fan_mon.windows++;
  leds(best);
  HAL_GPIO_TogglePin(LD6_GPIO_Port, LD6_Pin);       /* blue: alive */
}
