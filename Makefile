PYTHON ?= python3
STEPS ?= 1000000
SEEDS ?= 0 1 2
EPISODES ?= 200
HISTORY ?= 4

.PHONY: setup lint test cpp parity train eval factors reproduce paced clean

setup:  ## install the package with dev tools
	$(PYTHON) -m pip install -e ".[dev]"

lint:
	ruff check .
	ruff format --check .

test:
	$(PYTHON) -m pytest -q

cpp:  ## build the C++ library, parity test and deploy_loop against pip-installed MuJoCo
	$(PYTHON) -m sim2sim.policy_io fixture --out build/fixture
	cmake -S cpp -B build/cpp $$($(PYTHON) scripts/mujoco_paths.py) -DFIXTURE_DIR=$(CURDIR)/build/fixture
	cmake --build build/cpp -j
	cd build/cpp && ctest --output-on-failure

parity: cpp  ## closed-loop check: C++ deploy_loop must reproduce the Python rollout
	$(PYTHON) -m sim2sim.parity generate --policy build/fixture/policy.bin --out build/parity
	./build/cpp/deploy_loop --policy build/fixture/policy.bin --model src/sim2sim/assets/arm.xml \
	    --params build/parity/params.txt --episodes build/parity/episodes.txt \
	    --out build/parity/actual_final.txt
	$(PYTHON) -m sim2sim.parity compare --expected build/parity/expected_final.txt \
	    --actual build/parity/actual_final.txt

train:  ## train nominal, domain-randomised, and DR + observation-history policies per seed
	for s in $(SEEDS); do \
	  $(PYTHON) -m sim2sim.train --mode nominal --seed $$s --steps $(STEPS) --out runs/nominal_s$$s; \
	  $(PYTHON) -m sim2sim.train --mode dr --seed $$s --steps $(STEPS) --out runs/dr_s$$s; \
	  $(PYTHON) -m sim2sim.train --mode dr --history $(HISTORY) --seed $$s --steps $(STEPS) \
	      --out runs/drh$(HISTORY)_s$$s; \
	done

eval:  ## robustness sweep over perturbation levels; writes results/{eval.json,RESULTS.md,robustness.png}
	$(PYTHON) -m sim2sim.evaluate \
	    --runs $(foreach s,$(SEEDS),runs/nominal_s$(s) runs/dr_s$(s) runs/drh$(HISTORY)_s$(s)) \
	    --episodes $(EPISODES)

factors:  ## per-factor evaluation (which held-out change breaks each policy); writes results/FACTORS.md
	$(PYTHON) -m sim2sim.factors \
	    --runs $(foreach s,$(SEEDS),runs/nominal_s$(s) runs/dr_s$(s) runs/drh$(HISTORY)_s$(s)) \
	    --episodes $(EPISODES)

paced: cpp  ## timing of the C++ loop at a fixed 50 Hz (12000 cycles = 4 minutes); needs a trained run
	./build/cpp/deploy_loop --policy runs/dr_s0/policy.bin --model src/sim2sim/assets/arm.xml \
	    --params build/parity/params.txt --episodes build/parity/episodes.txt --paced 12000

reproduce: train eval parity  ## everything that produces the numbers in the README

clean:
	rm -rf build runs results
