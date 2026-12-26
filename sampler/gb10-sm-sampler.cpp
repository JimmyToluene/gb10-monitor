// Prints, once a second, how busy every SM of a GB10 is, as one line of JSON.
//
// It samples the GPU's own hardware counters with NVIDIA's NvPerf library, for all programs together, and keeps
// the value of every unit. It needs one right, CAP_PERFMON; `make install` gives it to this program only.
// Because it runs with that right it takes no options, reads no environment variables, and loads the library
// from a path fixed when it is built, which only root can write to.
#include <dlfcn.h>
#include <signal.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "nvperf_host.h"
#include "nvperf_target.h"
#include "nvperf_device_host.h"
#include "nvperf_device_target.h"
#ifndef NVPERF_LIBRARY
#error "NVPERF_LIBRARY: full path of libnvperf_grfx_host.so"
#endif

static void *library;
static bool session;
static void leave(int code);
static void check(NVPA_Status s, const char *what) {
    if (!s) return;
    const char *name = nullptr, *more = nullptr; NVPW_NVPAStatusToString(s, &name, &more);
    fprintf(stderr, "%s: %s %s\n", what, name ? name : "error", more ? more : ""); leave(1);
}
#define PARAMS(call, name) call##_Params name; memset(&name, 0, sizeof name); name.structSize = call##_Params_STRUCT_SIZE
#define CALL(call, name) do { static auto f = (decltype(&call))dlsym(library, #call); \
    if (!f) { fprintf(stderr, "%s is missing in the library\n", #call); leave(1); } check(f(&name), #call); } while (0)
extern "C" NVPA_Status NVPW_CUDA_LoadDriver(NVPW_InitializeTarget_Params *);      // takes the same two fields
static void leave(int code) {
    if (session) {
        session = false; PARAMS(NVPW_GPU_PeriodicSampler_EndSession, p);
        auto end = (decltype(&NVPW_GPU_PeriodicSampler_EndSession))dlsym(library, "NVPW_GPU_PeriodicSampler_EndSession");
        if (end) end(&p);
    }
    exit(code);
}
static volatile sig_atomic_t stopped;
static void on_signal(int) { stopped = 1; }

enum { BUSY, TENSOR, RT, CLOCK, METRICS };
struct Metric { const char *name; int peak; int units; size_t record; };   // peak: the most one unit counts in a clock
// Not every set of counters will do: together with smsp__cycles_active, sm__inst_executed makes a busy GPU write 63 MB/s
// instead of 0.07 MB/s, more than the buffer takes.
static Metric metric[METRICS] = {                 // units, read from the library: 192 are four for each SM, 48 one, 24 one for each pair of SMs
    {"smsp__cycles_active", 1},                   // a quarter of an SM has work
    {"sm__pipe_tensor_cycles_active_realtime", 4},  // counted for two SMs together: both show their average
    {"rtcore__cycles_executed", 1},               // counted for two SMs together
    {"gpc__cycles_elapsed", 1},                   // the clock
};
static const int SMS = 48;
static const double INTERVAL = 0.25;            // seconds for one hardware sample; short enough for counters of 32 bits
static const uint32_t SAMPLES = 240;            // kept before the buffer starts anew
static const size_t RECORDS = 16 << 20;         // bytes for the hardware to write to. The library's own estimate is too small by far: it was full after 4 samples instead of 100, and then sampling stops for good

// Counter data, as found by inspection; NVIDIA does not document it:
// - a table lists for each counter a key (8 bytes), its first record (4) and its number of units (2); its place, entry size and length stand at bytes 68, 76, 84
// - the first sample starts at the byte given 40 bytes after the table, the distance to the next one 120 bytes after it
// - in each sample a counter has one record for the total and then one for each unit; a record is 4 x 64 bit: observations, value, 0, 0.
// At each start the program writes known numbers in this layout and compares them with what the library reads there.
// It gives no output if they differ, or if later a record does not have this form.
struct Entry { uint64_t key; uint32_t record; uint16_t units; };
static std::vector<Entry> table(const std::vector<uint64_t> &prefix) {
    const char *p = (const char *)prefix.data(); size_t bytes = prefix.size() * 8; uint64_t at, size, n; memcpy(&at, p + 68, 8); memcpy(&size, p + 76, 8); memcpy(&n, p + 84, 8);
    std::vector<Entry> out;
    if (size != 24 || n > 64 || at > bytes || at + size * n > bytes) { fprintf(stderr, "Unknown layout of the counter table\n"); leave(1); }
    for (uint64_t i = 0; i < n; i++) { Entry e; memcpy(&e.key, p + at + size * i, 8); memcpy(&e.record, p + at + size * i + 8, 4); memcpy(&e.units, p + at + size * i + 12, 2); out.push_back(e); }
    return out;
}
static std::vector<uint64_t> counter_prefix(const char *chip, const NVPW_RawCounterRequest *requests, size_t n, size_t *bytes) {
    PARAMS(NVPW_CounterDataBuilder_Create, c); c.pChipName = chip; CALL(NVPW_CounterDataBuilder_Create, c);
    { PARAMS(NVPW_CounterDataBuilder_AddRawCounters, p); p.pCounterDataBuilder = c.pCounterDataBuilder; p.rawCounterRequestStructSize = NVPW_RAW_COUNTER_REQUEST_STRUCT_SIZE; p.numRawCounterRequests = n; p.pRawCounterRequests = requests; CALL(NVPW_CounterDataBuilder_AddRawCounters, p); }
    PARAMS(NVPW_CounterDataBuilder_GetCounterDataPrefix, g); g.pCounterDataBuilder = c.pCounterDataBuilder; CALL(NVPW_CounterDataBuilder_GetCounterDataPrefix, g);
    std::vector<uint64_t> out(g.bytesCopied / 8 + 1); *bytes = g.bytesAllocated = g.bytesCopied; g.pBuffer = (uint8_t *)out.data(); CALL(NVPW_CounterDataBuilder_GetCounterDataPrefix, g);
    { PARAMS(NVPW_CounterDataBuilder_Destroy, p); p.pCounterDataBuilder = c.pCounterDataBuilder; CALL(NVPW_CounterDataBuilder_Destroy, p); }
    return out;
}
static uint64_t word(const std::vector<uint64_t> &image, size_t byte) { uint64_t x; memcpy(&x, (const char *)image.data() + byte, 8); return x; }

// The counters hold GPC 3 first and GPC 0 last; within a GPC, TPC 0 to 5 with two SMs each. Checked on a DGX Spark:
// work on chosen SMs lit the places where the driver's own table has them, for all 48.
static int unit_of(int sm) { return (3 - sm / 12) * 12 + sm % 12; }

int main() {
    signal(SIGTERM, on_signal); signal(SIGINT, on_signal); signal(SIGPIPE, SIG_IGN);
    library = dlopen(NVPERF_LIBRARY, RTLD_NOW | RTLD_LOCAL);
    if (!library) { fprintf(stderr, "%s\n", dlerror()); return 1; }
    { PARAMS(NVPW_InitializeHost, p); CALL(NVPW_InitializeHost, p); }
    { PARAMS(NVPW_InitializeTarget, p); CALL(NVPW_InitializeTarget, p); CALL(NVPW_CUDA_LoadDriver, p); }
    PARAMS(NVPW_GPU_PeriodicSampler_GetCounterAvailability, av); std::vector<uint64_t> available;
#ifdef OFFLINE
    const char *chip = "GB20B";
#else
    PARAMS(NVPW_Device_GetNames, names); CALL(NVPW_Device_GetNames, names); const char *chip = names.pChipName;
    if (strcmp(chip, "GB20B")) { fprintf(stderr, "The GPU is %s, not the GB20B of a GB10\n", chip); return 1; }
    PARAMS(NVPW_GPU_PeriodicSampler_IsGpuSupported, sup); CALL(NVPW_GPU_PeriodicSampler_IsGpuSupported, sup);
    if (!sup.isSupported) { fprintf(stderr, "The driver does not support sampling on this GPU\n"); return 1; }
    CALL(NVPW_GPU_PeriodicSampler_GetCounterAvailability, av); available.resize(av.counterAvailabilityImageSize / 8 + 1); av.pCounterAvailabilityImage = (uint8_t *)available.data(); CALL(NVPW_GPU_PeriodicSampler_GetCounterAvailability, av);
#endif

    // Metrics and the counters they are made of.
    PARAMS(NVPW_Device_MetricsEvaluator_CalculateScratchBufferSize, sb); sb.pChipName = chip; CALL(NVPW_Device_MetricsEvaluator_CalculateScratchBufferSize, sb);
    std::vector<uint64_t> scratch(sb.scratchBufferSize / 8 + 1);
    PARAMS(NVPW_Device_MetricsEvaluator_Initialize, me); me.pScratchBuffer = (uint8_t *)scratch.data(); me.scratchBufferSize = sb.scratchBufferSize; me.pChipName = chip;
    if (available.size()) { me.pCounterAvailabilityImage = (uint8_t *)available.data(); me.counterAvailabilityImageSize = av.counterAvailabilityImageSize; }
    CALL(NVPW_Device_MetricsEvaluator_Initialize, me);
    NVPW_MetricsEvaluator *evaluator = me.pMetricsEvaluator;
    std::vector<std::string> rawNames(METRICS); std::vector<NVPW_RawCounterRequest> requests;
    for (int i = 0; i < METRICS; i++) {
        Metric &m = metric[i];
        NVPW_MetricEvalRequest request; std::string full = std::string(m.name) + ".sum";
        PARAMS(NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest, c); c.pMetricsEvaluator = evaluator; c.pMetricName = full.c_str(); c.pMetricEvalRequest = &request; c.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE;
        static auto convert = (decltype(&NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest))dlsym(library, "NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest");
        if (!convert) { fprintf(stderr, "Unknown library\n"); return 1; }
        check(convert(&c), full.c_str());
        PARAMS(NVPW_MetricsEvaluator_GetMetricRawDependencies, d); d.pMetricsEvaluator = evaluator; d.pMetricEvalRequests = &request; d.numMetricEvalRequests = 1; d.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE; d.metricEvalRequestStrideSize = sizeof(NVPW_MetricEvalRequest);
        CALL(NVPW_MetricsEvaluator_GetMetricRawDependencies, d);
        if (d.numRawDependencies != 1) { fprintf(stderr, "%s is made of %zu counters, 1 expected\n", m.name, d.numRawDependencies); return 1; }
        const char *one; d.ppRawDependencies = &one; d.numOptionalRawDependencies = 0; CALL(NVPW_MetricsEvaluator_GetMetricRawDependencies, d);
        rawNames[i] = one;
    }
    for (auto &n : rawNames) { NVPW_RawCounterRequest r; memset(&r, 0, sizeof r); r.pRawCounterName = n.c_str(); r.domain = NVPW_RAW_COUNTER_DOMAIN_INVALID; r.keepInstances = 1; requests.push_back(r); }

    // Configuration for the hardware.
    PARAMS(NVPW_Device_RawCounterConfig_Create, rc); rc.pChipName = chip; rc.activityKind = NVPA_ACTIVITY_KIND_REALTIME_SAMPLED; CALL(NVPW_Device_RawCounterConfig_Create, rc); NVPW_RawCounterConfig *raw = rc.pRawCounterConfig;
    if (available.size()) { PARAMS(NVPW_RawCounterConfig_SetCounterAvailability, p); p.pRawCounterConfig = raw; p.pCounterAvailabilityImage = (uint8_t *)available.data(); CALL(NVPW_RawCounterConfig_SetCounterAvailability, p); }
    PARAMS(NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains, ad); ad.pRawCounterConfig = raw; CALL(NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains, ad);
    std::vector<NVPW_RawCounterDomain> domains(ad.numAvailableDomains); ad.pAvailableDomains = domains.data(); CALL(NVPW_RawCounterConfig_GetAllAvailableRawCounterDomains, ad);
    { PARAMS(NVPW_RawCounterConfig_BeginPassGroup, p); p.pRawCounterConfig = raw; p.numDomains = domains.size(); p.pDomains = domains.data(); CALL(NVPW_RawCounterConfig_BeginPassGroup, p); }
    { PARAMS(NVPW_RawCounterConfig_AddRawCounters, p); p.pRawCounterConfig = raw; p.rawCounterRequestStructSize = NVPW_RAW_COUNTER_REQUEST_STRUCT_SIZE; p.numRawCounterRequests = requests.size(); p.pRawCounterRequests = requests.data(); CALL(NVPW_RawCounterConfig_AddRawCounters, p); }
    { PARAMS(NVPW_RawCounterConfig_EndPassGroup, p); p.pRawCounterConfig = raw; p.numDomains = domains.size(); p.pDomains = domains.data(); CALL(NVPW_RawCounterConfig_EndPassGroup, p); }
    { PARAMS(NVPW_RawCounterConfig_GetNumPasses, p); p.pRawCounterConfig = raw; CALL(NVPW_RawCounterConfig_GetNumPasses, p); if (p.numPasses != 1) { fprintf(stderr, "The counters need %zu passes, 1 expected\n", p.numPasses); return 1; } }
    { PARAMS(NVPW_RawCounterConfig_GenerateConfigImage, p); p.pRawCounterConfig = raw; CALL(NVPW_RawCounterConfig_GenerateConfigImage, p); }
    PARAMS(NVPW_RawCounterConfig_GetConfigImage, ci); ci.pRawCounterConfig = raw; CALL(NVPW_RawCounterConfig_GetConfigImage, ci);
    std::vector<uint64_t> config(ci.bytesCopied / 8 + 1); ci.bytesAllocated = ci.bytesCopied; ci.pBuffer = (uint8_t *)config.data(); CALL(NVPW_RawCounterConfig_GetConfigImage, ci);
    size_t prefixBytes, one; std::vector<uint64_t> prefix = counter_prefix(chip, requests.data(), requests.size(), &prefixBytes); auto entries = table(prefix);
    for (int i = 0; i < METRICS; i++) {          // the key of a counter: the table of a set that holds only this counter
        auto single = table(counter_prefix(chip, &requests[i], 1, &one)); bool found = false;
        for (auto &e : entries) if (single.size() == 1 && e.key == single[0].key) { metric[i].record = e.record; metric[i].units = e.units; found = true; }
        if (!found) { fprintf(stderr, "Unknown layout of the counter table (%s)\n", metric[i].name); return 1; }
    }
    if (metric[BUSY].units != 192 || metric[TENSOR].units != SMS || metric[RT].units != SMS / 2 || metric[CLOCK].units != 4) { fprintf(stderr, "Unexpected number of units\n"); return 1; }

    // Room for the samples.
    NVPW_GPU_PeriodicSampler_CounterDataImageOptions options; memset(&options, 0, sizeof options); options.structSize = NVPW_GPU_PeriodicSampler_CounterDataImageOptions_STRUCT_SIZE;
    options.pCounterDataPrefix = (uint8_t *)prefix.data(); options.counterDataPrefixSize = prefixBytes; options.maxSamples = SAMPLES; options.appendMode = NVPW_PERIODIC_SAMPLER_COUNTER_DATA_APPEND_MODE_LINEAR;
    PARAMS(NVPW_GPU_PeriodicSampler_CounterDataImage_CalculateSize, cs); cs.pOptions = &options; CALL(NVPW_GPU_PeriodicSampler_CounterDataImage_CalculateSize, cs);
    size_t bytes = cs.counterDataImageSize; std::vector<uint64_t> image(bytes / 8 + 1); uint8_t *img = (uint8_t *)image.data();
    auto anew = [&] { PARAMS(NVPW_GPU_PeriodicSampler_CounterDataImage_Initialize, p); p.pOptions = &options; p.pCounterDataImage = img; p.counterDataImageSize = bytes; CALL(NVPW_GPU_PeriodicSampler_CounterDataImage_Initialize, p); };
    anew();
    size_t after = word(prefix, 68) + word(prefix, 76) * word(prefix, 84), first = word(image, after + 40), step = word(image, after + 120), records = 0;
    for (auto &m : metric) records = std::max(records, m.record + 1 + m.units);
    if (step < 8 + 32 * records || first + step * SAMPLES != bytes) { fprintf(stderr, "Unknown layout of the counter data (first %zu, step %zu, size %zu)\n", first, step, bytes); return 1; }
    auto place = [&](size_t sample, const Metric &m, int unit) { return first + 8 + step * sample + 32 * (m.record + 1 + unit); };

    // Known numbers, read back by the library.
    PARAMS(NVPW_MetricsEvaluator_SetDeviceAttributes, da); da.pMetricsEvaluator = evaluator; da.pCounterDataImage = img; da.counterDataImageSize = bytes; CALL(NVPW_MetricsEvaluator_SetDeviceAttributes, da);
    int right = 0, all = 0;
    for (size_t s : {0, 1, (int)SAMPLES - 1}) for (auto &m : metric) for (int u = 0; u < m.units; u++) { uint64_t r[4] = {1, 1000000 * (s + 1) + 1000 * (&m - metric) + u, 0, 0}; memcpy(img + place(s, m, u), r, 32); }
    for (size_t s : {0, 1, (int)SAMPLES - 1}) for (int i = 0; i < METRICS; i++) for (const char *rollup : {".sum", ".avg.pct_of_peak_sustained_elapsed"}) {
        Metric &m = metric[i]; bool share = rollup[1] == 'a'; if (share && i == CLOCK) continue;
        NVPW_MetricEvalRequest request; std::string full = std::string(m.name) + rollup;
        PARAMS(NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest, c); c.pMetricsEvaluator = evaluator; c.pMetricName = full.c_str(); c.pMetricEvalRequest = &request; c.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE; CALL(NVPW_MetricsEvaluator_ConvertMetricNameToMetricEvalRequest, c);
        double v = 0, sum = 0, clock = 0; PARAMS(NVPW_MetricsEvaluator_EvaluateToGpuValues, p); p.pMetricsEvaluator = evaluator; p.pMetricEvalRequests = &request; p.numMetricEvalRequests = 1; p.metricEvalRequestStructSize = NVPW_MetricEvalRequest_STRUCT_SIZE; p.metricEvalRequestStrideSize = sizeof request;
        p.pCounterDataImage = img; p.counterDataImageSize = bytes; p.rangeIndex = s; p.pMetricValues = &v; CALL(NVPW_MetricsEvaluator_EvaluateToGpuValues, p);
        for (int u = 0; u < m.units; u++) sum += word(image, place(s, m, u) + 8);
        for (int u = 0; u < 4; u++) clock += word(image, place(s, metric[CLOCK], u) + 8) / 4.0;
        double want = share ? 100 * sum / m.units / m.peak / clock : sum; bool ok = v > want * (1 - 1e-9) && v < want * (1 + 1e-9); all++; right += ok;
        if (!ok) fprintf(stderr, "sample %zu %s: the library reads %g, written was %g\n", s, full.c_str(), v, want);
    }
    if (right != all) { fprintf(stderr, "Unknown layout of the counter data (%d of %d known numbers read back)\n", right, all); return 1; }
#ifdef OFFLINE
    printf("One pass; the library reads back all %d known numbers\n", all);
    return 0;
#endif
    anew();

    // Start sampling.
    uint32_t trigger = NVPW_GPU_PERIODIC_SAMPLER_TRIGGER_SOURCE_GPU_TIME_INTERVAL;
    PARAMS(NVPW_GPU_PeriodicSampler_BeginSession_V2, bs); bs.maxNumUndecodedSamplingRanges = 1; bs.pTriggerSources = &trigger; bs.numTriggerSources = 1; bs.samplingInterval = (uint64_t)(INTERVAL * 1e9); bs.recordBufferSize = RECORDS; bs.recordBufferAppendMode = NVPW_GPU_PERIODIC_SAMPLER_RECORD_BUFFER_APPEND_MODE_KEEP_OLDEST;
    CALL(NVPW_GPU_PeriodicSampler_BeginSession_V2, bs); session = true;
    { PARAMS(NVPW_GPU_PeriodicSampler_SetConfig, p); p.pConfig = (uint8_t *)config.data(); p.configSize = ci.bytesCopied; CALL(NVPW_GPU_PeriodicSampler_SetConfig, p); }
    { PARAMS(NVPW_GPU_PeriodicSampler_StartSampling, p); CALL(NVPW_GPU_PeriodicSampler_StartSampling, p); }

    size_t done = 0; int without = 0;           // seconds without a new sample
    for (;;) {
        timespec pause = {1, 0}; nanosleep(&pause, nullptr);
        if (stopped) leave(0);
        PARAMS(NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2, st); st.queryNumUnreadBytes = 1; CALL(NVPW_GPU_PeriodicSampler_GetRecordBufferStatus_V2, st);
        if (st.numUnreadBytes) {
            PARAMS(NVPW_GPU_PeriodicSampler_DecodeCounters_V3, d); d.pCounterDataImage = img; d.counterDataImageSize = bytes; d.numBytesToRead = st.numUnreadBytes; CALL(NVPW_GPU_PeriodicSampler_DecodeCounters_V3, d);
            PARAMS(NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer, a); a.numBytes = d.numBytesConsumed; CALL(NVPW_GPU_PeriodicSampler_AcknowledgeRecordBuffer, a);
        }
        PARAMS(NVPW_PeriodicSampler_CounterData_GetInfo, info); info.pCounterDataImage = img; info.counterDataImageSize = bytes; CALL(NVPW_PeriodicSampler_CounterData_GetInfo, info);
        size_t now = info.numCompletedRanges;
        std::vector<double> value[METRICS]; double cycles = 0; size_t n = 0;
        for (int i = 0; i < METRICS; i++) value[i].resize(metric[i].units);
        for (size_t s = done; s < now; s++) {
            PARAMS(NVPW_PeriodicSampler_CounterData_GetSampleTime, t); t.pCounterDataImage = img; t.rangeIndex = s; CALL(NVPW_PeriodicSampler_CounterData_GetSampleTime, t);
            if (t.timestampStart == 0) continue;          // the very first sample has no beginning
            n++;
            for (int i = 0; i < METRICS; i++) for (int u = 0; u < metric[i].units; u++) {
                size_t at = place(s, metric[i], u); uint64_t v = word(image, at + 8);
                if (word(image, at) > 1 || (!word(image, at) && v) || word(image, at + 16) || word(image, at + 24)) {
                    fprintf(stderr, "Unknown layout of the counter data (sample %zu, %s, unit %d:", s, metric[i].name, u);
                    for (int k = -4; k < 8; k++) fprintf(stderr, " %lu", (unsigned long)word(image, at + 8 * k));
                    fprintf(stderr, ")\n"); leave(1);
                }
                value[i][u] += v; if (i == CLOCK) cycles += v / 4.0;
            }
        }
        done = now; without = n ? 0 : without + 1;
        if (without == 5) { fprintf(stderr, "No new samples for 5 seconds\n"); leave(1); }      // the monitor starts the program again
        if (n) {
            auto list = [&](const char *name, int i, int each, double scale, const char *format) {      // each: values printed for one SM
                scale = cycles > 0 ? scale / cycles / metric[i].peak : 0;
                int units = metric[i].units, have = units / SMS; printf("\"%s\":[", name);
                for (int sm = 0; sm < SMS; sm++) for (int k = 0; k < each; k++) {
                    int u = unit_of(sm); double x = 0;
                    if (units == SMS / 2) x = value[i][u / 2];
                    else if (each == have) x = value[i][u * have + k];
                    else { for (int q = 0; q < have; q++) x += value[i][u * have + q] / have; }
                    if (sm + k) putchar(',');
                    printf(format, x * scale);
                }
                putchar(']'); };
            putchar('{'); list("busy", BUSY, 4, 100, "%.1f");           // percent of the time, for each quarter of an SM
            putchar(','); list("tensor", TENSOR, 1, 100, "%.1f");       // percent of the possible work, average of two SMs
            putchar(','); list("rt", RT, 1, 100, "%.1f");               // the same, measured for two SMs together
            printf("}\n");
            if (fflush(stdout)) leave(0);       // the reader has gone
        }
        if (done + 30 > SAMPLES) { anew(); done = 0; }
    }
}
