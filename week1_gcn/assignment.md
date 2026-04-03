# 3주차 과제: GCN으로 Cora Node Classification

## 과제 목표

Cora 데이터셋에서 GCN 기반 노드 분류 **Test Accuracy 80% 이상** 달성

## 환경 세팅

```bash
pip install torch torch-geometric matplotlib numpy
```

> PyG 설치가 안 될 경우: https://pytorch-geometric.readthedocs.io/en/latest/install/installation.html

## 베이스라인 실행

```bash
python baseline_gcn.py
```

커맨드라인 옵션:
```bash
python baseline_gcn.py --hidden 16 --epochs 200 --lr 0.01 --dropout 0.5
```

## 베이스라인 스펙

| 항목 | 값 |
|---|---|
| 모델 | 2-layer GCN (Kipf & Welling, 2017) |
| Hidden dim | 16 |
| Dropout | 0.5 |
| Optimizer | Adam (lr=0.01, weight_decay=5e-4) |
| Epochs | 200 |
| 예상 Test Acc | ~81% |

## 과제 (택 2 이상)

### Task 1. 하이퍼파라미터 튜닝
`hidden_channels`, `lr`, `dropout`, `weight_decay`를 바꿔가며 성능 변화를 관찰하고 표로 정리하라.

### Task 2. 레이어 수에 따른 성능 비교 (Over-smoothing 관찰)
GCN 레이어를 2, 4, 8, 16층으로 늘려가며 정확도를 비교하라. Over-smoothing이 발생하는 지점을 찾고 그 원인을 설명하라.

> 힌트: `GCN` 클래스를 수정하여 `num_layers` 파라미터를 추가

### Task 3. GCN을 직접 구현 (PyG의 MessagePassing 활용)
`GCNConv`를 사용하지 않고, `MessagePassing` 클래스를 상속하여 GCN 레이어를 직접 구현하라.

```python
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import add_self_loops, degree

class MyGCNConv(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='add')
        # TODO: 구현
        pass

    def forward(self, x, edge_index):
        # TODO: self-loop 추가, 정규화, 메시지 전파
        pass

    def message(self, x_j, norm):
        # TODO: 이웃 노드 메시지에 정규화 적용
        pass
```

### Task 4. MLP와 성능 비교
그래프 구조를 사용하지 않는 MLP를 구현하고, GCN과 성능을 비교하라. 그래프 구조 정보가 노드 분류에 얼마나 중요한지 분석하라.

## 제출

- 수정한 코드 (.py)
- 실험 결과 정리 (표 또는 그래프 포함)
- 간단한 분석 (왜 그런 결과가 나왔는지)

## 참고 자료

- 원논문: [Semi-Supervised Classification with GCN](https://arxiv.org/abs/1609.02907)
- CS224W Lecture 7
- PyG GCNConv 문서: https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.nn.conv.GCNConv.html
