CC ?= clang
CFLAGS ?= -std=c17 -O2 -Wall -Wextra -Werror -pedantic -fPIC -Iinclude
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SHLIB_EXT := dylib
  SHLIB_FLAGS := -dynamiclib
else
  SHLIB_EXT := so
  SHLIB_FLAGS := -shared
endif

BUILD_DIR := build
CORE_SRCS := src/km_runtime.c src/km_hal_host.c
SANITIZE_FLAGS := -std=c17 -O1 -g -Wall -Wextra -Werror -pedantic -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude

.PHONY: all clean bench asan

all: $(BUILD_DIR)/libkm_rt.$(SHLIB_EXT) $(BUILD_DIR)/km_rt_host

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/libkm_rt.$(SHLIB_EXT): $(CORE_SRCS) include/km_contract.h include/km_hal.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(SHLIB_FLAGS) $(CORE_SRCS) -o $@

$(BUILD_DIR)/km_rt_host: $(CORE_SRCS) src/km_cli_host.c include/km_contract.h include/km_hal.h | $(BUILD_DIR)
	$(CC) $(CFLAGS) $(CORE_SRCS) src/km_cli_host.c -o $@

asan: $(CORE_SRCS) src/km_cli_host.c include/km_contract.h include/km_hal.h | $(BUILD_DIR)
	$(CC) $(SANITIZE_FLAGS) $(CORE_SRCS) src/km_cli_host.c -o $(BUILD_DIR)/km_rt_host_asan
	./$(BUILD_DIR)/km_rt_host_asan

bench: $(BUILD_DIR)/km_rt_host
	./$(BUILD_DIR)/km_rt_host

clean:
	rm -rf $(BUILD_DIR)
