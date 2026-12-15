export DBT_SEND_ANONYMOUS_USAGE_STATS := false
PY := python

.PHONY: all bronze warehouse rebuild train report replay original test fixture clean

all: warehouse train report        ## download, build, test, train, report

bronze:                            ## land the raw file as monthly partitions (downloads from Zenodo if needed)
	$(PY) -m pipeline.ingest

warehouse: bronze                  ## dbt models + every data test; picks up only re-landed months
	cd dbt && dbt build --profiles-dir .

rebuild: bronze                    ## rebuild every month from scratch (after changing model SQL)
	cd dbt && dbt build --profiles-dir . --full-refresh

train:                             ## out-of-time model -> reports/model.json
	$(PY) -m model.train

report:                            ## lender view and drift -> reports/policy.json, reports/drift.json
	$(PY) -m model.policy
	$(PY) -m monitor.drift

replay:                            ## load the 2% sample quarter by quarter, testing after each load
	CREDIT_DATA_DIR=$(CURDIR)/data/replay $(PY) -m pipeline.replay --src tests/fixtures/loans_sample.csv.gz

original:                          ## re-run the project's original recipe for comparison (slow)
	$(PY) -m model.original_method

test:
	$(PY) -m pytest -q tests

fixture:                           ## re-cut the 2% sample used by tests and CI
	$(PY) -m pipeline.make_fixture

clean:
	rm -rf data dbt/target dbt/logs
