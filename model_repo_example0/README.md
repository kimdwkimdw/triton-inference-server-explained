# model_repo_example0

이 예제는 `f(x) = (2x + 3)^2` 를 Triton `ensemble`로 억지로 쪼개서 설명하는 용도다.

## 구성

- `mul2`
  - `x -> 2x`
- `add3`
  - `x -> x + 3`
- `square`
  - `x -> x^2`
- `f_x_ensemble`
  - `mul2 -> add3 -> square`

각 모델은 서로 독립적인 `model_repository/<model_name>` 단위다.
각 모델에 `dynamic_batching`을 켜 두었고, client는 여러 요청을 동시에 보내서 batching이 실제로 일어나는지 server log로 확인할 수 있다.

입력 `x`는 `1-D vector`다. 예를 들어 `[1, 2, 3]`을 넣으면 element-wise로 `(2x + 3)^2`가 적용되어 `[25, 49, 81]`이 나온다.

## 실행

```bash
./run_server.sh
python3 client_async_demo.py
docker logs triton-model-repo-example0
```

## 기대 포인트

- Triton의 진짜 단위는 함수 1개가 아니라 `모델 단위 + config + scheduler`라는 점
- 각 모델이 independent하게 batching된다는 점
- 최종 서비스는 `ensemble`이지만, 내부 step은 각각 별도 모델이라는 점
