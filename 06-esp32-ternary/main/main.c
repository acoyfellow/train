#include <stdio.h>
#include <string.h>
#include <math.h>
#include <ctype.h>
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "esp_wifi.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "esp_http_server.h"
#include "nvs_flash.h"
#include "models_tbin.h"
#include "lcd_m5stickc.h"

static const char *TAG = "ternary-esp32";
static const char *CLASSES[4] = {"direct_chat", "inspect_read", "edit_build", "deploy_ship"};

typedef struct {
    const char *name;
    const uint8_t *flash_ptr;
    uint32_t len;
    const char *acc;
    int num_classes;
} brain_slot_t;

static const brain_slot_t SLOTS[3] = {
    { "ROUTER",   ROUTER_TBIN,     ROUTER_TBIN_LEN,     "94%", 4 },
    { "GUARD",    GUARD_TBIN,      GUARD_TBIN_LEN,      "93%", 4 },
    { "NIGHTGLS", NIGHTGLASS_TBIN, NIGHTGLASS_TBIN_LEN, "92%", 5 },
};

static int ACTIVE_SLOT = 0;
static uint8_t ACTIVE_TBIN[8272];
static uint32_t ACTIVE_LEN = 8256;
static uint32_t WEIGHT_GEN = 1;
static uint32_t RUN_COUNT = 0;
static int64_t AVG_US = 0;

static void load_slot(int idx) {
    ACTIVE_SLOT = idx % 3;
    ACTIVE_LEN = SLOTS[ACTIVE_SLOT].len;
    memcpy(ACTIVE_TBIN, SLOTS[ACTIVE_SLOT].flash_ptr, ACTIVE_LEN);
}

static inline uint32_t fnv1a(const char *s, size_t len) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

static void encode_text(const char *text, uint8_t bits[512]) {
    memset(bits, 0, 512);
    char tok[64];
    int tlen = 0;
    for (size_t i = 0; ; i++) {
        char c = text[i];
        if (isalnum((unsigned char)c) || c == '_' || c == '-') {
            if (tlen < 63) tok[tlen++] = (char)tolower((unsigned char)c);
        } else {
            if (tlen > 0) {
                uint32_t h = fnv1a(tok, tlen);
                bits[h & 511] = 1;
                tlen = 0;
            }
            if (c == '\0') break;
        }
    }
}

typedef struct {
    int cls;
    float conf;
    int64_t us;
} infer_res_t;

static infer_res_t run_ternary(const char *text) {
    int64_t t0 = esp_timer_get_time();
    uint8_t x[512];
    encode_text(text, x);

    int n_cls = SLOTS[ACTIVE_SLOT].num_classes;
    const uint8_t *w1 = ACTIVE_TBIN + 16;
    const uint8_t *w2 = w1 + (64 * 512) / 4;

    int32_t h[64];
    for (int j = 0; j < 64; j++) {
        int32_t acc = 0;
        const uint8_t *row = w1 + j * 128;
        for (int i = 0; i < 512; i++) {
            if (!x[i]) continue;
            uint8_t code = (row[i >> 2] >> ((i & 3) * 2)) & 3;
            if (code == 1) acc += 1;
            else if (code == 2) acc -= 1;
        }
        h[j] = acc > 0 ? acc : 0;
    }

    float logits[5];
    float max_l = -1e9f;
    for (int c = 0; c < n_cls; c++) {
        int32_t acc = 0;
        const uint8_t *row = w2 + c * 16;
        for (int j = 0; j < 64; j++) {
            if (!h[j]) continue;
            uint8_t code = (row[j >> 2] >> ((j & 3) * 2)) & 3;
            if (code == 1) acc += h[j];
            else if (code == 2) acc -= h[j];
        }
        logits[c] = (float)acc * 0.25f;
        if (logits[c] > max_l) max_l = logits[c];
    }

    float sum = 0.0f;
    int best = 0;
    for (int c = 0; c < n_cls; c++) {
        logits[c] = expf(logits[c] - max_l);
        sum += logits[c];
        if (logits[c] > logits[best]) best = c;
    }
    infer_res_t r = { .cls = best, .conf = logits[best] / sum, .us = esp_timer_get_time() - t0 };
    return r;
}

static void run_bench_50x(void) {
    gpio_set_level(PIN_LED, 0);
    int64_t t0 = esp_timer_get_time();
    for (int i = 0; i < 50; i++) {
        run_ternary("run wrangler deploy to staging and check health");
    }
    AVG_US = (esp_timer_get_time() - t0) / 50;
    RUN_COUNT += 50;
    gpio_set_level(PIN_LED, 1);
}

static void refresh_ui(void) {
    int bat = axp192_battery_pct();
    m5stickc_draw_micromodel(
        SLOTS[ACTIVE_SLOT].name, ACTIVE_LEN, SLOTS[ACTIVE_SLOT].acc,
        AVG_US, WEIGHT_GEN, RUN_COUNT, bat
    );
}

static void button_task(void *arg) {
    int prev_a = 1, prev_b = 1;
    int ticks = 0;
    while (1) {
        int a = gpio_get_level(PIN_BTNA);
        int b = gpio_get_level(PIN_BTNB);
        if (prev_a == 1 && a == 0) {
            run_bench_50x();
            refresh_ui();
            ESP_LOGI(TAG, "BtnA 50x bench on %s: avg %lld us", SLOTS[ACTIVE_SLOT].name, (long long)AVG_US);
        }
        if (prev_b == 1 && b == 0) {
            load_slot(ACTIVE_SLOT + 1);
            run_bench_50x();
            refresh_ui();
            ESP_LOGI(TAG, "BtnB switched brain -> %s (%u B, avg %lld us)", SLOTS[ACTIVE_SLOT].name, (unsigned)ACTIVE_LEN, (long long)AVG_US);
        }
        prev_a = a;
        prev_b = b;
        if (++ticks >= 300) { // refresh battery % every ~15s
            ticks = 0;
            refresh_ui();
        }
        vTaskDelay(pdMS_TO_TICKS(50));
    }
}

static esp_err_t info_handler(httpd_req_t *req) {
    char resp[320];
    snprintf(resp, sizeof(resp),
        "{\"board\":\"M5StickC Plus\",\"brain\":\"%s\",\"bytes\":%u,\"weightGen\":%u,\"avgUs\":%lld,\"runs\":%u,\"batteryPct\":%d,\"freeHeap\":%u}\n",
        SLOTS[ACTIVE_SLOT].name, (unsigned)ACTIVE_LEN, (unsigned)WEIGHT_GEN,
        (long long)AVG_US, (unsigned)RUN_COUNT, axp192_battery_pct(), (unsigned)esp_get_free_heap_size());
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, resp);
}

static esp_err_t route_handler(httpd_req_t *req) {
    gpio_set_level(PIN_LED, 0);
    char buf[256];
    int n = httpd_req_recv(req, buf, sizeof(buf) - 1);
    if (n < 0) { gpio_set_level(PIN_LED, 1); return ESP_FAIL; }
    buf[n] = '\0';
    infer_res_t r = run_ternary(buf);
    RUN_COUNT++;
    AVG_US = r.us;
    refresh_ui();
    gpio_set_level(PIN_LED, 1);
    char resp[256];
    snprintf(resp, sizeof(resp),
        "{\"brain\":\"%s\",\"class\":%d,\"topic\":\"%s\",\"confidence\":%.3f,\"us\":%lld,\"weightGen\":%u}\n",
        SLOTS[ACTIVE_SLOT].name, r.cls, CLASSES[r.cls & 3], r.conf, (long long)r.us, (unsigned)WEIGHT_GEN);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, resp);
}

static esp_err_t weights_handler(httpd_req_t *req) {
    if (req->content_len != 8256 && req->content_len != 8272) {
        httpd_resp_set_status(req, "400 Bad Request");
        return httpd_resp_sendstr(req, "{\"error\":\"expected 8256 or 8272 bytes (.tbin)\"}\n");
    }
    gpio_set_level(PIN_LED, 0);
    int64_t t0 = esp_timer_get_time();
    size_t got = 0;
    while (got < (size_t)req->content_len) {
        int r = httpd_req_recv(req, (char *)(ACTIVE_TBIN + got), req->content_len - got);
        if (r <= 0) { gpio_set_level(PIN_LED, 1); return ESP_FAIL; }
        got += (size_t)r;
    }
    ACTIVE_LEN = got;
    WEIGHT_GEN++;
    int64_t us = esp_timer_get_time() - t0;
    run_bench_50x();
    refresh_ui();
    gpio_set_level(PIN_LED, 1);
    char resp[256];
    snprintf(resp, sizeof(resp),
        "{\"ok\":true,\"weightGen\":%u,\"bytes\":%u,\"swapUs\":%lld,\"avgUs\":%lld}\n",
        (unsigned)WEIGHT_GEN, (unsigned)got, (long long)us, (long long)AVG_US);
    httpd_resp_set_type(req, "application/json");
    return httpd_resp_sendstr(req, resp);
}

static void start_wifi_ap(void) {
    esp_netif_init();
    esp_event_loop_create_default();
    esp_netif_create_default_wifi_ap();
    wifi_init_config_t cfg = WIFI_INIT_CONFIG_DEFAULT();
    esp_wifi_init(&cfg);
    wifi_config_t ap_cfg = {
        .ap = { .ssid = "ternary-esp32", .ssid_len = 13, .max_connection = 4, .authmode = WIFI_AUTH_OPEN }
    };
    esp_wifi_set_mode(WIFI_MODE_AP);
    esp_wifi_set_config(WIFI_IF_AP, &ap_cfg);
    esp_wifi_start();
}

void app_main(void) {
    nvs_flash_init();
    m5stickc_lcd_init();
    load_slot(0);
    run_bench_50x();
    refresh_ui();

    xTaskCreate(button_task, "buttons", 4096, NULL, 5, NULL);

    start_wifi_ap();
    httpd_config_t hcfg = HTTPD_DEFAULT_CONFIG();
    httpd_handle_t srv = NULL;
    if (httpd_start(&srv, &hcfg) == ESP_OK) {
        httpd_uri_t u_info = { .uri = "/info", .method = HTTP_GET, .handler = info_handler };
        httpd_uri_t u_route = { .uri = "/route", .method = HTTP_POST, .handler = route_handler };
        httpd_uri_t u_weights = { .uri = "/weights", .method = HTTP_POST, .handler = weights_handler };
        httpd_register_uri_handler(srv, &u_info);
        httpd_register_uri_handler(srv, &u_route);
        httpd_register_uri_handler(srv, &u_weights);
        ESP_LOGI(TAG, "3-BRAIN MICRO-MODEL LAB LIVE | bat=%d%% | avg=%lld us | free=%u B",
            axp192_battery_pct(), (long long)AVG_US, (unsigned)esp_get_free_heap_size());
    }
}
