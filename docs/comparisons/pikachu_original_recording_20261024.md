# 원본 표현을 보존한 평가 재생 녹화

사용자는 게임 플레이 영상에 원래 사운드·강타 효과·득점 연출을 모두 유지하고,
4배속을 만들지 않도록 요청했다. 단순 물리 상태를 스프라이트로 다시 그리는 진단 영상은
이 요구를 충족하지 않는다.

최종 영상은 pinned DuckLL `21e32c13becec2a55fe24082d8720667b894cd76`의 수정하지 않은
controller/view/PikaAudio 및 원본 이미지·음원으로 만든 1배속 재생이다. iteration 2080의
왼쪽 평가 패배(L8+serve, 0:15)를 저장된 행동·물리/RNG 상태로 재현했다. 실제 학습 중에
찍은 영상이나 새 정책 학습이 아니라 상태 복원을 포함하는 결정론적 평가 재생이다.

원래 물리는 활성 프레임마다 실행되며 소리 플래그를 생성한다. 득점 이후에는 원래
controller의 slow motion, fade, READY와 경기 종료 연출을 진행한다. 다음 활성 프레임을
요청할 때만 bridge가 평가 상태를 복원하여 표현용 RNG가 저장된 대전을 바꾸지 않게 했다.
Pixi CanvasRenderer의 프레임을 25 FPS 시간표로 인코딩하고 PikaAudio/pixi-sound의 원래
음원·볼륨·스테레오 필터·compressor 그래프를 같은 시계의 OfflineAudioContext에서 렌더했다.

| 항목 | 확인값 |
|---|---:|
| 활성 물리 프레임 | 24,885 |
| 표현 프레임 | 26,077 |
| 최종 길이 | 1,043.08초 (17:23.08) |
| 영상 | H.264, 864×608, 25 FPS, 1배속 |
| 음성 | AAC, 48 kHz, stereo |
| 사운드 이벤트 | 3,005 |
| READY 전환 | 14 |

MP4 SHA-256: `64e0010f333aa7281618bb768acc8b704cd6a829135e16b8d4a229210c85a79c`.
[검증 메타데이터](pikachu_original_recording_20261024.json)에 소스 해시·효과·오디오 검사 결과가 있다.
로컬 제작 디렉터리는 `measurements/pikachu_original_recording/`, 최종 영상은
`public/output/faithful.mp4`다. 영상·빌드 산출물·다운로드 원본은 Git에 넣지 않는다.

`tools.benchmark.record_pikachu_eval`은 물리 trace 추출 도구로 기본 동작을 제한했다.
기존 간이 렌더러는 `--diagnostic-render`로 명시적으로 선택해야 하고 원본 플레이 영상으로
표기하지 않는다. 이 진단 경로는 로컬 ffmpeg 도구와 Pillow가 필요하며 1배속만 만든다.
위 원본 표현 녹화 workflow는 로컬 원본·제작 스크립트가 필요한 보관 자료이며,
범용으로 설치 가능한 녹화 CLI라고 주장하지 않는다.
