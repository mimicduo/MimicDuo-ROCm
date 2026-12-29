UV_RUN ?= uv run
HIP_VISIBLE_DEVICES ?= 0
ROCR_VISIBLE_DEVICES ?= 0
BONES_PT ?=
MMAP_DIR ?=
PRIOR_TABLES ?=
ALLOW_NO_PRIORS ?= 0
OUT_DIR ?= runs/mimicduo_rocm_s0
SEED ?= 0
DEVICE ?= cuda:0
CKPT ?=
BENCH_MODE ?= breakdown
BENCH_STAGE ?= both
BENCH_ITERS ?= 40
BENCH_OUT ?= results/rocm_bench.json

export HIP_VISIBLE_DEVICES
export ROCR_VISIBLE_DEVICES

.PHONY: sync clean build test train eval bench

sync:
	uv sync

clean:
	rm -f build/*.so

build:
	$(UV_RUN) mimicduo/nn/rocm_nn_build.py --force

test:
	PYTHONPATH=$(CURDIR) $(UV_RUN) pytest -v tests/

train:
	UV_RUN="$(UV_RUN)" HIP_VISIBLE_DEVICES="$(HIP_VISIBLE_DEVICES)" ROCR_VISIBLE_DEVICES="$(ROCR_VISIBLE_DEVICES)" \
	MMAP_DIR="$(MMAP_DIR)" BONES_PT="$(BONES_PT)" PRIOR_TABLES="$(PRIOR_TABLES)" \
	ALLOW_NO_PRIORS="$(ALLOW_NO_PRIORS)" OUT_DIR="$(OUT_DIR)" SEED="$(SEED)" DEVICE="$(DEVICE)" \
	bash configs/train.sh

eval:
	UV_RUN="$(UV_RUN)" HIP_VISIBLE_DEVICES="$(HIP_VISIBLE_DEVICES)" ROCR_VISIBLE_DEVICES="$(ROCR_VISIBLE_DEVICES)" \
	CKPT="$(CKPT)" BONES_PT="$(BONES_PT)" MMAP_DIR="$(MMAP_DIR)" OUT_DIR="$(OUT_DIR)" DEVICE="$(DEVICE)" \
	bash configs/eval.sh

bench:
	PYTHONPATH=$(CURDIR) $(UV_RUN) scripts/bench_training.py \
		--mode "$(BENCH_MODE)" --stage "$(BENCH_STAGE)" --iters "$(BENCH_ITERS)" \
		--bones-pt "$(BONES_PT)" --device "$(DEVICE)" --out "$(BENCH_OUT)"
