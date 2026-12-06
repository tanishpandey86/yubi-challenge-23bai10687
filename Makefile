run:
	docker build -t yubi-mm . && docker run --rm yubi-mm

test:
	PYTHONPATH=src pytest -q tests