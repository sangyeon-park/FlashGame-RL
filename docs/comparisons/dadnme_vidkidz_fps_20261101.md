# vidkidz.tistory.com/605 프레임률 확인 (2026-11-01)

해당 페이지는 WAFlash를 사용한다. Ruffle이 아니다.

- 페이지가 실제로 불러오는 DadNMe-Newgrounds.swf를 내려받아 SWF 헤더에서 **45fps**를 확인했다.
- 플레이어 onload 메타데이터의 framerate는 **45**, canvas의 waf-content-fps 속성도 **45**였다.
- 페이지 wafOptions에는 프레임률 강제 설정이 없었다(로깅용 onload 외 resourceMap만 존재).
- 실제 사이트를 headless Chrome에서 실행한 10초 구간에 canvas WebGL clear가 453회였고,
  첫~마지막 이벤트 간 평균은 약 **45.31회/초**였다. 이는 화면 렌더링 측정이며 AVM1 로직 프레임을 직접 계수한 것은 아니다.
- 따라서 30fps로 제한된 설정이라는 근거는 없고, 45fps 기준 실행이라는 근거가 있다.
  사용자가 플레이했던 기기/시점에서 성능 저하가 있었는지는 이 측정으로 판단할 수 없다.
- 사이트 SWF SHA256은 164467fe4bee04719525d2f2390c2060a0a641ac11495b7e6365ae493ad5cb0d로,
  학습에 사용한 SWF와 파일 및 압축 해제 본문 해시가 모두 다르다. 구체적인 게임 로직 차이는 별도 조사 대상이다.

원본 페이지: https://vidkidz.tistory.com/605
측정 근거: measurements/dadnme_vidkidz_20261101/result.json, runtime_final.json,
swf_metadata.json, page.html, player.js, runtime.js, website.swf.
