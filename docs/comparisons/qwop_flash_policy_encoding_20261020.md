# Flash 정책 관측 캐시·스케일 수정

2026-10-20. 새 인코딩: `html5_motor_scale_v1`. 원본 게임 물리, 제어기, raw 288필드 export, 보상 계산은 변경하지 않았다. HTML5 공통 인코딩도 그대로다. Flash의 정책 입력 투영 전에만 캐시를 정리한다. 기본 입력 차원은 253으로 유지한다.

## HTML5에서 확인한 처리

`envs/qwop/html/native_state.js`는 `m_motorSpeed/10`을 export한다. `envs/qwop/html/state.py`의 추가 `SCALES`는 비어 있다. HTML5 원본 `games/qwop/html/assets/QWOP.min.js` 제어기는 Q일 때 팔꿈치 target -10, W일 때 +10을 설정하고 Q/W가 없을 때 팔꿈치를 다시 0으로 만들지는 않는다. 따라서 팔꿈치의 이전 명령 캐시가 남을 수 있다. Flash spring은 비활성 모터에도 ±1e6을 써서 /10 후 ±100,000이 들어왔던 것이 문제였다.

동일한 random action 배열로 수집한 각 엔진 512개 상태에서 확인한 범위:

| 정책 motor speed 입력 | HTML5 | Flash 기존 | Flash 수정 |
|---|---|---|---|
| 목 | 0 | 0, ±100,000 | 0 |
| 양쪽 팔꿈치 | 0, ±1 | ±1, ±100,000 | 0, ±1 |
| 양쪽 발목 | 0 | ±0.2 | 0 |
| 양쪽 어깨 | 0, ±0.2 | 동일 | 동일 |
| 양쪽 고관절·무릎 | 0, ±0.25 | 동일 | 동일 |
| 허들 관절 | 0 | 0 | 0 |

목·발목 등 비활성 모터 목표값은 정책 입력에서 0으로 정리한다. 팔꿈치는 유효한 /10 명령 범위 [-1,1] 안의 캐시는 유지하고, 그 밖의 비활성 spring 캐시는 0으로 만든다. ±100,000을 ±1로 clipping하면 spring 각도 부호를 실제 Q/W 명령처럼 만들기 때문에 그렇게 처리하지 않았다. 활성 모터 목표값은 변경하지 않는다.

이는 HTML5의 **단위와 입력 범위**를 맞추는 처리다. HTML5가 이전 팔꿈치 명령을 유지하는 시간적 캐시 내용까지 재현하는 것은 아니다. Flash에는 Q/W가 없을 때 spring 값이 덮어쓰이므로 제거 후 0이 된다. 정책 인코딩에 별도의 가상 제어기 상태를 추가하지 않았다. 두 게임의 실제 자세·힘·각속도 분포가 다른 부분을 임의의 계수로 같게 만들지도 않았다.

## 버전과 기존 모델 호환성

- 새 `FlashConfig()` / 기본 Flash 환경은 `policy_encoding='html5_motor_scale_v1'`을 사용한다.
- 새 config/checkpoint에는 이 필드가 저장된다.
- `FlashConfig.from_dict()` 및 공통 checkpoint loader는 필드가 없는 옛 설정을 `raw_v0`로 복원한다. 기존 모델을 새 입력으로 조용히 평가하지 않는다.
- JSON/dict에서 새 설정을 만들 때는 `policy_encoding`을 명시한다. 필드가 없는 JSON/dict는 역사적 설정으로 취급된다.
- 옛 모델의 동일 설정 재개는 raw 버전을 유지해야 한다. resume 검사는 입력 버전 변경을 허용하지 않는다.
- 직접 `FlashConfig(**old_dict)`로 옛 파일을 읽는 외부 스크립트는 `FlashConfig.from_dict(old_dict)` 또는 공통 `checkpoint_env_config()`를 사용해야 한다.
- 정책 parity 도구와 기존 transfer loader도 저장된 버전을 따른다. 기존 완료 run 및 source snapshot은 변경하지 않았다.

새 설정 예:

```python
from envs.qwop.flash.config import FlashConfig
config = FlashConfig(backend='direct')
assert config.policy_encoding == 'html5_motor_scale_v1'
```

## 검증 결과

같은 초기 seed 2 가중치와 같은 Flash 512개 상태를 고정한 forward 검사이며 optimizer step은 없다.

| 지표 | Flash 기존 | Flash 수정 | HTML5 기준 표본 |
|---|---:|---:|---:|
| 관측 절댓값 최대 | 100,000 | 108.458 | 176.315 |
| 정책 엔트로피, nats | 0.0433 | 2.6879 | 2.6576 |
| 최대 행동 확률 평균 | 98.54% | 11.77% | 12.15% |
| 가치 출력 절댓값 평균 | 199.533 | 0.2783 | 0.3064 |

별도로 수정된 초기 정책으로 새로 수집한 256개 상태에서는 엔트로피 2.6972, 최대 행동 확률 평균 11.46%, 관측 절댓값 최대 60이었다. 이 수치는 초기 분포 포화가 풀린 결과이며 학습 성공률이나 완주 기록은 아니다.

8개 회귀 검사가 통과했다. 여기에는 native 입력 불변, 활성 모터·나머지 필드 불변, feature 부분집합, 옛 체크포인트 ABI 복원, 수정 전후 동일 행동열의 보상·종료·거리·시간·final observation 대응, inactive mask와 autoreset, 기존 착지·넘어짐 구분 검사가 포함된다. Ruffle 환경의 기존 종료·timeout 검사 2개도 이 8개에 포함된다.

원래 frozen 학습 소스와 direct physics/worker/math/geometry/bridge 및 HTML5 공통 export·인코딩의 10개 파일 SHA256이 모두 일치했다. 기존 Flash 모델 파일 해시도 그대로다.

구현: `envs/qwop/flash/state.py`, 설정: `envs/qwop/flash/config.py`, 회귀 검사: `tests/test_qwop_flash_encoding.py`. 수치·해시·채널 범위는 `measurements/qwop_flash_encoding_20261020/validation.json`, 재현 스크립트는 같은 폴더의 `validate.py`에 있다. 이번 작업에서 새 학습은 시작하지 않았다.
