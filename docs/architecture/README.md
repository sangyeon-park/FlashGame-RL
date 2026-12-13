# 구조 문서

이 폴더의 PROJECT_STRUCTURE·FILE_CATALOG·FOLDER_INDEX·DOCUMENT_INDEX와 file_inventory는 2026-10-12 재구성 전 조사 기록이다. 당시 경로는 archive/legacy와 이관 manifest에서 찾을 수 있다. 용량이 큰 자동 생성물인 FILE_CATALOG·DOCUMENT_INDEX·file_inventory는 Git에 포함하지 않는다.

현행 구조와 사용법은 [README](../../README.md), [API](../API.md), [이관 안내](../MIGRATION.md)에 정리했다. 새 조사는 `python tools/project_inventory.py`로 수행하며 current 하위에 출력하므로 원래 조사 기록을 덮어쓰지 않는다. 결과 junction과 기타 reparse point는 재귀 탐색하지 않는다.
