# Triton Inference Server Explained

이 저장소는 `f(x) = (2x + 3)^2`를 아주 작은 Triton model repository 예제로 쪼개서 설명하기 위한 저장소다.

- `model_repo_example0`
  - Python backend (`mul2`, `add3`, `square`, `f_x_ensemble`)
- `torch-example`
  - Torch backend (`mul2_pt`, `add3_pt`, `square_pt`, `f_x_ensemble_pt`)
- `docker-compose.yml`
  - `nvcr.io/nvidia/tritonserver:26.03-py3` + Prometheus + Grafana

## 빠른 시작

Triton 이미지는 NGC(`nvcr.io`)에서 내려받는다. 환경에 따라 pull 전에 `docker login nvcr.io`가 먼저 필요할 수 있다.

기본값은 Python backend 예제다.

```bash
TRITON_MODEL_REPO=./model_repo_example0/model_repository docker compose up -d
curl -fsS http://localhost:8000/v2/health/ready
```

Torch backend 예제로 바꾸고 싶으면 model repository만 바꾸면 된다.

```bash
TRITON_MODEL_REPO=./torch-example/model_repository docker compose up -d
curl -fsS http://localhost:8000/v2/health/ready
```

TorchScript 파일을 다시 생성하고 싶으면 로컬 Python 환경에 `torch`가 설치되어 있어야 하고, 그다음 아래를 실행하면 된다.

```bash
python3 torch-example/export_models.py
```

로그와 종료:

```bash
docker compose logs -f triton
docker compose down -v
```

## tritony 예제 호출

필요 패키지:

```bash
python3 -m pip install numpy tritonclient[all] tritony
```

Python backend ensemble 호출:

```bash
python3 tritony_client_demo.py --model-name f_x_ensemble --server-url localhost:8001
```

Torch backend ensemble 호출:

```bash
python3 tritony_client_demo.py --model-name f_x_ensemble_pt --server-url localhost:8001
```

`tritony`는 model config를 읽어서 input/output spec을 알아내므로, 여기서는 model name과 gRPC endpoint만 주면 된다.

## Metrics 보기

`docker compose up -d`를 띄우면 아래가 같이 올라온다.

- Triton metrics endpoint: `http://localhost:8002/metrics`
- Prometheus: `http://localhost:9090`
- Grafana: `http://localhost:3000`
  - 기본 계정: `admin` / `admin`
  - provisioned dashboard: `Triton / Triton Overview`

직접 metrics를 확인하려면:

```bash
curl -fsS http://localhost:8002/metrics | rg 'nv_inference_(request_success|count|exec_count|queue_duration_us|compute_infer_duration_us)'
```

특히 아래 지표를 보면 dynamic batching이 보인다.

- `nv_inference_request_success`
  - 성공한 request 수
- `nv_inference_count`
  - 실제 inference 수. batch size만큼 증가한다.
- `nv_inference_exec_count`
  - 모델 execution 수. dynamic batching이 되면 request 수보다 천천히 증가한다.
- `nv_inference_queue_duration_us`
  - queue에 머문 누적 시간
- `nv_inference_compute_infer_duration_us`
  - 실제 infer 누적 시간

`Average Dynamic Batch Size` 패널은 `nv_inference_count / nv_inference_exec_count`를 그린다.

## 예제 디렉터리 메모

- [model_repo_example0/README.md](./model_repo_example0/README.md)
  - Python backend에서 `request_count` 로그를 직접 보기 쉽다.
- [torch-example/README.md](./torch-example/README.md)
  - Torch backend는 stats endpoint나 Prometheus metrics로 batching 확인하는 쪽이 더 자연스럽다.
