# torch-example

이 예제는 `1-D vector` 입력에 대해 `f(x) = (2x + 3)^2` 를 TorchScript `.pt` 모델 3개로 쪼개고, Triton `ensemble`로 다시 합치는 예제다.

## 구성

- `mul2_pt`
  - TorchScript model
- `add3_pt`
  - TorchScript model
- `square_pt`
  - TorchScript model
- `f_x_ensemble_pt`
  - 세 모델을 순서대로 묶은 ensemble

## 사용 순서

1. `.pt` 파일 export
2. Triton 실행
3. async client 실행

```bash
python3 export_models.py
./run_server.sh
python3 client_async_demo.py
docker logs triton-torch-example
curl -s http://localhost:8000/v2/models/mul2_pt/stats | python3 -m json.tool
```

## 주의점

- LibTorch backend는 입력/출력 이름 규칙이 있다.
- 여기서는 `input__0`, `output__0` naming convention을 사용했다.
- 1-D vector 입력을 batching하려고 `dims: [ -1 ]` 로 열어 두었다.
- Python backend 버전과 달리 torch backend는 model 내부에서 `request_count` 로그를 직접 찍기 어렵다.
- 대신 stats endpoint에서 `inference_count` 와 `execution_count`, `batch_stats` 를 보면 batching이 실제로 일어났는지 확인할 수 있다.
