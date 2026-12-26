# make                gets NVIDIA's library and builds gb10-sm-sampler
# make check          tests it without the GPU and without rights
# sudo make install   installs both and gives gb10-sm-sampler, and nothing else, the right to read GPU performance counters
#
# The library is NVIDIA's (Nsight Perf SDK licence, in the archive) and comes from their release page. The copy in
# Nsight Systems 2025.3, which DGX OS has, does not work: it does not store the counts as plain numbers.
RELEASE = nvperf-core-2026.4.1-linux-aarch64
URL = https://github.com/NVIDIA/nvperf-core/releases/download/v2026.4.1/$(RELEASE).tar.xz
ARCHIVE_SUM = 3d2c7e1f9920194799d95db40b6ff842581acd64a19f4234ed037d12c3fcba74
LIBRARY_SUM = 5145f70bc484d6bd964f8210d7292cec63df414241973464eaa1f1656366fb93
LIBRARY = nvperf/lib/libnvperf_grfx_host.so
PREFIX = /usr/local
LIBDIR = $(PREFIX)/lib/gb10-monitor
BUILD = $(CXX) -std=c++17 -O2 -Wall -Invperf

all: gb10-sm-sampler $(LIBRARY)

gb10-sm-sampler: gb10-sm-sampler.cpp Makefile
	$(BUILD) -DNVPERF_LIBRARY='"$(LIBDIR)/libnvperf_grfx_host.so"' -o $@ $< -ldl

$(LIBRARY):
	mkdir -p nvperf/lib
	curl -fL --retry 3 -o nvperf/lib/archive.tar.xz $(URL)
	echo "$(ARCHIVE_SUM)  nvperf/lib/archive.tar.xz" | sha256sum -c
	tar -xJf nvperf/lib/archive.tar.xz -C nvperf/lib --strip-components=1 $(RELEASE)/lib "$(RELEASE)/NVIDIA Nsight Perf SDK License (28Sept2022).pdf"
	cp -L nvperf/lib/lib/a64/libnvperf_grfx_host.so $@
	rm -r nvperf/lib/lib nvperf/lib/archive.tar.xz
	touch $@

check: gb10-sm-sampler.cpp $(LIBRARY)
	$(BUILD) -DOFFLINE -DNVPERF_LIBRARY='"$(CURDIR)/$(LIBRARY)"' -o gb10-sm-sampler-check $< -ldl
	./gb10-sm-sampler-check

install:
	echo "$(LIBRARY_SUM)  $(LIBRARY)" | sha256sum -c
	install -D -m 644 $(LIBRARY) $(LIBDIR)/libnvperf_grfx_host.so
	install -D -m 755 gb10-sm-sampler $(PREFIX)/bin/gb10-sm-sampler
	setcap cap_perfmon+ep $(PREFIX)/bin/gb10-sm-sampler

uninstall:
	rm -f $(PREFIX)/bin/gb10-sm-sampler $(LIBDIR)/libnvperf_grfx_host.so
	-rmdir $(LIBDIR)

clean:
	rm -rf gb10-sm-sampler gb10-sm-sampler-check nvperf/lib
.PHONY: all check install uninstall clean
