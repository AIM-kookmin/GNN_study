# GNN Study

국민대 AI/ML 학술동아리 AIM | 2026-1학기 GNN 스터디

## 스터디 목표

- GNN 핵심 알고리즘(GCN, GraphSAGE, GAT, GIN)을 이론 + PyG 실습으로 이해
- 그래프 트랜스포머(Graphormer, HGT) 논문 독해
- 지식 그래프(TransE), 추천 시스템(PinSage) 응용

## 구조

```
GNN_study/
├── docs/                    # 로드맵 등 문서
├── week1_gcn/               # GCN + Cora Node Classification
│   ├── baseline_gcn.ipynb   # 베이스라인 노트북 (Test Acc ~81%)
│   ├── assignment.md        # 과제 안내
│   └── requirements.txt
└── README.md
```

## 환경 세팅

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torch-geometric matplotlib numpy scipy
```

> PyG 설치 문제 시: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

## 주차별 진행

| 주차 | 주제 | 실습 | 상태 |
|:---:|---|---|:---:|
| 1 | GCN | Cora Node Classification, 80%+ 달성 | ✅ |
| 2 | GraphSAGE | 대규모 그래프 mini-batch 학습 | |
| 3 | GAT | Attention 가중치 히트맵 시각화 | |
| 4 | GIN | Graph Classification | |
| 5 | Graphormer | OGB 벤치마크 비교 | |
| 6 | HGT | OAG 이종 그래프 | |
| 7 | TransE | 지식 그래프 링크 예측 | |
| 8 | PinSage | 미니 추천 시스템 | |

## 참고 자료

- [Stanford CS224W](https://cs224w.stanford.edu)
- [PyTorch Geometric 튜토리얼](https://pytorch-geometric.readthedocs.io)
- [DGL 튜토리얼](https://docs.dgl.ai)
