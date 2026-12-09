<div align="center">

# 고정된 VLA의 초기 noise를 강화학습으로 조종하기

**Latent-Noise RL for a Frozen VLA**

이우진 · 강균묵 (서강대학교, 강화학습개론 기말 프로젝트)

[![프로젝트 페이지](https://img.shields.io/badge/프로젝트_페이지-2a78d6?style=for-the-badge)](https://wjlee02.github.io/RL-project/)
[![보고서 PDF](https://img.shields.io/badge/보고서-PDF-15171c?style=for-the-badge)](report/report.pdf)
[![보고서 PPTX](https://img.shields.io/badge/보고서-PPTX-15171c?style=for-the-badge)](report/report.pptx)
[![학습된 모델](https://img.shields.io/badge/학습된_모델-15171c?style=for-the-badge)](https://github.com/wjlee02/RL-project/releases)
[![DSRL 논문](https://img.shields.io/badge/arXiv-2506.15799-8a8985?style=for-the-badge)](https://arxiv.org/abs/2506.15799)

</div>

> 모방학습으로 만든 VLA는 비슷한 잡기 실수를 자주 반복한다. VLA를 재학습하지 않고, VLA가 무작위로 뽑던 **초기 noise를 강화학습(SAC) 정책이 상황에 맞게 골라** 로봇의 잡기(grasp) 성공률을 높인다.

## 과제 항목별 위치

| 과제 항목 | 이 저장소에서 볼 곳 |
|---|---|
| 프로젝트 주제와 목표 | [§1 문제 정의](#1-문제-정의) |
| 환경, 데이터, 전처리 | [§2](#2-방법-dsrl--sac-직접-구현), [§3](#3-실험-설정), [environment/](environment/) |
| State / action / reward | [§2 MDP 표](#2-방법-dsrl--sac-직접-구현), [pick_env.py](environment/pick_env.py), [reward.py](environment/reward.py) |
| 강화학습 알고리즘과 하이퍼파라미터 | [§2](#2-방법-dsrl--sac-직접-구현), [agent_server.py](dsrl/agent_server.py), [experiments/configs/](experiments/configs/) |
| 실험 환경, 평가 지표 | [§3](#3-실험-설정), [§10](#10-실험-환경과-계산량), [train.py](experiments/train.py), [evaluate.py](experiments/evaluate.py) |
| 결과: 그래프·표, 알고리즘 비교, seed별 신뢰구간 | [핵심 결과](#핵심-결과), [§4](#4-결과), [reproduced.txt](results/reproduced.txt) |
| 토의, 결론, 개선사항 | [§5](#5-토의와-한계) |
| 실행 방법 | [§7](#7-실행-방법) |
| 학습된 모델 다운로드 | [§8](#8-학습된-모델) |

## 핵심 결과

![main result](figures/fig3_main_result.png)

평가: 양팔 로봇 시뮬레이터 RoboTwin의 `put_object_cabinet` 작업, 평가 seed 26개, 첫 시도 잡기 성공률.

| 방법 | 손잡이 잡기 | 물체 잡기 |
|---|---|---|
| 기본 VLA noise | 0.55 | 0.72 |
| 무작위 noise | 0.46 | 0.74 |
| 작은 무작위 noise (RL과 비슷한 크기, 대조 실험) | 0.51 | 0.74 |
| noise 0 (대조 실험) | 0.62 | 0.73 |
| SAC v2 (논문 설정) | 0.52 | 0.74 |
| **SAC v3 (안정화)** | 0.54 | **0.82** |
| 상한: 무작위 noise 6개 중 최선 | 0.69 | 0.92 |

- **물체 잡기:** 기본 대비 **+10.4%p** (seed별 짝지어 비교, 95% CI [+4.0, +18.0], 부호 검정 p = 0.021).
- **크기만 작게 해서는 안 된다:** RL이 고른 noise는 0 근처로 작다(평균 크기 0.20). 하지만 크기만 비슷하게 맞춘 무작위 noise(0.74)와 noise 0(0.73)은 기본(0.72)과 차이가 없었다. v3는 작은 무작위 noise보다도 +7.8%p 높다(95% CI [+2.5, +14.3], 8개 개선 / 2개 악화, p = 0.11).
- **손잡이 잡기:** 유의한 차이가 없다. noise 0이 0.62로 가장 높지만 이것도 기본과 유의한 차이는 없다(5개 개선 / 4개 악화, p = 1.0).
- **학습 안정성:** 논문 설정(v2)은 RL seed 3개 중 1개가 발산했고, 안정화한 v3는 3개 모두 안정적이었다.
- **표준 seed 50개 전체:** 물체 0.84 → 0.89 (+4.8%p, 95% CI [+1.1, +9.2], 부호 검정은 p = 0.18로 유의하지 않음). 개선은 실패가 잦은 상황에 집중되고, 이미 97% 성공하던 상황은 유지했다(0.97 → 0.96).

모든 수치는 `python analysis/reproduce.py`로 다시 계산된다.

---

## 1. 문제 정의

- **관찰 1: 실패를 회복하지 못한다.** π0.5 계열 VLA(연구실 자체 학습, 약 30억 파라미터)를 성공 시연만으로 학습했더니 잡기에 자주 실패했다. 재시도를 시켜도 비슷한 실수를 자주 반복했다.
- **관찰 2: noise가 출력을 결정한다.** flow matching VLA는 초기 noise를 출발점으로 10단계 결정적 계산을 해서 동작 묶음을 만든다.
  - 같은 noise를 넣으면 시뮬레이션 궤적 전체가 똑같이 재현된다(같은 VLA 서버 안에서 26/26 seed). 서버를 새로 띄우면 일부 궤적이 달라진다(§5).
  - 같은 상태에서도 **noise만 바꾸면 잡기 결과가 뒤집힌다**: 손잡이 62%, 물체 35%의 seed에서.
- **문제:** VLA는 고정한 채, 상황별로 초기 noise를 고르는 작은 정책을 강화학습으로 학습해서 첫 시도 잡기 성공률을 높일 수 있는가?

## 2. 방법: DSRL + SAC (직접 구현)

DSRL(Diffusion Steering via RL, [Wagenmaker et al., CoRL 2025](https://arxiv.org/abs/2506.15799))을 따라, VLA의 초기 noise 공간에서 강화학습을 한다.

| MDP | 정의 |
|---|---|
| 에피소드 | 팔 하나의 잡기 1회 (VLA 호출 3~4번) |
| State | head·wrist 카메라 이미지(64×64), 팔 관절과 그리퍼(7차원), 팔 구분, 잡기 안에서 몇 번째 호출인지 |
| Action | 초기 noise 32차원, 각 값 ∈ [−1, 1]. 호출마다 한 줄을 골라 동작 묶음의 16스텝에 반복 |
| Reward | 잡기 직후 시뮬레이터 판정: 잡음 1 / 놓침·동작 멈춤 0 (희소 보상, 종료). 판정은 reward에만 쓰고 정책 입력에는 넣지 않음 |
| γ | 0.99 |

- **데이터:** 별도 데이터셋 없이, 정책이 시뮬레이터와 상호작용하며 직접 모은다(online RL).
- **전처리:** 카메라 이미지를 64×64로 줄이고(영역 평균) [−0.5, 0.5]로 맞춘다. 팔 구분은 one-hot, 호출 번호는 10으로 나눈다. noise 범위 ±1은 사전 실험으로 정했다(±2에서는 성공률이 크게 떨어지고 동작이 멈춘다).
- **왜 강화학습인가:** 어떤 noise가 성공하는지 정답 라벨이 없고 VLA는 black box라서, 시행착오로만 알 수 있다.

**구조** ([dsrl/agent_server.py](dsrl/agent_server.py), 153만 파라미터)
- CNN 인코더: 합성곱 4층, 특징 50차원
- Actor: MLP 128×3, tanh 가우시안
- Critic: MLP 10개 앙상블, 목표값은 무작위 2개의 최솟값

**하이퍼파라미터**
- batch 256, actor lr 1e-4, critic lr 3e-4, τ 0.005
- 목표 엔트로피 −16, gradient steps / transition(UTD) 20, random-shift 증강

**v3 안정화** (보고 결과에 사용)
- 수치적으로 안정된 tanh log 확률
- gradient clipping 10
- 엔트로피 계수 하한 0.01

**학습 방식**
- online, 비동기로 학습했다. 시뮬레이터 10~12개를 동시에 돌렸다.
- run당 6,000 transition(잡기 약 1,640회)을 모았고, GPU 1장으로 약 2시간 걸렸다.
- RL seed는 3개다.
- UTD는 명목 20이었지만, GPU를 시뮬레이터와 공유해서 실제로는 run마다 11~18이었다.

## 3. 실험 설정

- **평가셋:** 표준 seed 50개 중, DSRL 이전의 다른 실험에서 잡기 실패가 있었던 26개(어려운 케이스)를 미리 정해서 썼다. 나머지 24개는 보조 확인용으로 따로 평가했다.
- **같은 시작 상태 비교:** 잡기 이전 단계의 noise를 고정했다. 시뮬레이터와 VLA는 noise만 같으면 결정적이라서, 같은 VLA 서버 안에서는 모든 방법이 동일한 잡기 시작 상태에서 비교된다. 단, 평가는 서버를 4번 띄워서 했고, 서버가 바뀌면 시작 상태가 일부 달라진다(§5).
- **비교 대상:**
  - 기본 VLA noise (3회)
  - 무작위 noise (6종, 각 값 ∈ [−1, 1], 평균 크기 0.5)
  - 작은 무작위 noise (6종, 각 값 ∈ [−0.32, 0.32], 평균 크기 0.16): RL과 비슷한 크기의 대조군
  - noise 0: 대조군
  - SAC v2: 논문 설정
  - SAC v3: 안정화
  - SAC v3 관측 없음(context-free): 학습이 발산해서 비교에서 제외 (§5)
  - 상한: 무작위 noise 6종 중 최선
- **학습/평가 분리:** 학습 seed와 평가 seed는 겹치지 않는다.
- **통계:** 평가 seed별로 짝지어 비교했다. bootstrap 95% CI와 부호 검정을 썼고, SAC는 평가한 모든 체크포인트(1k~6k transition, run당 6~7개)를 seed별로 합산했다.

## 4. 결과

| 그림 | 내용 |
|---|---|
| ![](figures/fig1_steerability.png) | **조종 가능성:** 같은 시작 상태에서 noise만 바꿔도 결과가 뒤집힌다 |
| ![](figures/fig2_learning_curves.png) | **학습곡선:** v3는 물체 잡기에서 기본보다 꾸준히 높고, v2는 seed 1개가 발산한다 |
| ![](figures/fig6_stability.png) | **학습 안정성:** v3는 RL seed 3개 모두 안정적이다. v2 seed 1과 관측 없는 run은 Q값이 폭발한다 |
| ![](figures/fig4_stall_bug.png) | **reward 설계 실수(v1):** 멈춘 잡기를 실패로 처리하지 않자, noise를 경계로 몰아 학습이 붕괴했다 |
| ![](figures/fig5_50seeds.png) | **표준 50 seed:** 실패 잦은 26개 vs 나머지 24개 |
| ![](figures/fig7_noise_size.png) | **RL이 고른 noise의 크기:** 최종 v3 정책 3개가 저장된 잡기 입력 24개에서 고른 값. 대부분 0 근처(평균 크기 0.20)이고, 약 10%만 0.5 이상이다 |

**정직하게 덧붙이는 점**
- +10.4%p는 1k~6k 체크포인트를 모두 합산한 값이다. 마지막 체크포인트만 보면 +5.1%p이고 유의하지 않다.
- v2는 26 seed에서만 평가했다.
- noise 0과 작은 무작위 noise는 나중에 새로 띄운 서버에서 평가했다(§5의 재현 항목 참고).

## 5. 토의와 한계

- **RL이 고른 noise는 물체 잡기를 유의하게 개선했다.** 원래 되던 상황(24 seed, 0.97)은 거의 그대로 유지했다(0.96).
- **개선이 "상황별 선택" 덕분인지는 확인하지 못했다.**
  - 관측을 0으로 지운 비교 실험(context-free)은 같은 안정화 설정에서도 발산했다(Q값 최대 50만). 그래서 관측의 효과를 판단할 수 없고, 결과표에서 뺐다. 수치는 `results/reproduced.txt`에 남겨두었다.
  - v3 정책의 noise는 크기가 작다(평균 크기 0.20, 무작위 noise는 0.5). VLA는 N(0, 1) noise로 학습되어 0 근처가 가장 익숙한 "평균적인" 동작이고, ±1에 가까운 값은 낯선 동작이나 멈춤으로 이어지기 쉽다(v1 붕괴가 그 예). 그래서 "작은 noise면 충분한가"를 확인했다. 크기만 맞춘 무작위 noise와 noise 0은 기본과 차이가 없었고, v3는 작은 무작위 noise보다 +7.8%p 높았다(95% CI [+2.5, +14.3], 부호 검정 p = 0.11). 즉 개선은 크기보다 어떤 값을 고르는지에서 나온 것으로 보이지만, 그 선택에 관측이 얼마나 기여하는지는 위 이유로 알 수 없다.
- **손잡이 잡기는 개선하지 못했다.** 정책이 결과를 바꿀 힘은 있지만(살린 seed와 망가뜨린 seed가 상쇄), 상황 구분에 실패했다. 성패가 손가락이 몇 mm 걸리는지로 갈려서 64×64 이미지로는 어려운 것으로 보인다.
- **재현은 같은 VLA 서버 안에서만 완전하다.** 같은 noise를 넣어도 서버를 새로 띄우면 일부 결과가 달라졌다(물체 잡기 26개 seed 중 6개, 0.69 → 0.77). 원인은 확인하지 못했다(GPU 계산 방식이 실행마다 미세하게 달라지는 것으로 추정). 그래서 방법마다 여러 번(체크포인트, RL seed, 여러 noise) 평가해 평균했다. 기본 noise와 같은 서버에서 평가한 v3 run(RL seed 2)만 비교해도 물체 잡기 +12.2%p(95% CI [+3.2, +21.8], p = 0.039)이고, 다른 서버의 v3 run 2개도 +9.6%p(9개 개선 / 0개 악화)로 같은 방향이다.
- **reward 설계와 안정화가 중요했다.** 멈춘 잡기를 벌하지 않은 v1은 물체 0.88 → 0.04로 붕괴했고, 논문 설정 그대로인 v2는 3개 중 1개가 발산했다.
- **개선 방향:** 발산하지 않는 관측 없음 비교 실험, 모든 방법을 한 서버에서 다시 평가, 고해상도 wrist 관측, 작업 전체 성공률 평가와 여러 작업으로 확장.
- **한계:**
  - 작업 1개
  - 첫 시도 잡기만 측정 (작업 전체 성공률은 측정 안 함)
  - DSRL은 VLA가 모르는 동작(놓친 뒤 다시 여는 재시도 등)을 새로 만들 수 없다

---

## 6. 저장소 구조

```
dsrl/
  agent_server.py              SAC 에이전트 서버 (학습 / --load-policy 평가 / --no-obs ablation)
  load_policy.py               학습된 정책을 불러와 관측 하나에 대한 noise 계산 (서버 없이)
  client.py                    시뮬레이터 쪽 클라이언트 (act / end 프로토콜, 잡기 단위 관리)
  openpi_noise_server_patch.py VLA 서버 쪽 연결 (openpi Policy.infer에 noise 전달)
  tests/toy_client.py          구현 검증: 정답을 아는 장난감 문제
environment/
  pick_env.py                  RL 환경: 잡기 1회 = 에피소드, noise 선택 방식, 에피소드 진행
  reward.py                    reward: 물체를 실제로 잡았는지 판정
  mock_backend.py              로봇 없이 전체 흐름을 돌려보는 모의 시뮬레이터
  run_episodes.py              seed 목록을 받아 에피소드 실행
experiments/
  train.py                     학습 1 run (에이전트 + 시뮬레이터 여러 개)
  evaluate.py                  평가 (학습된 정책 / 기본 noise / 무작위 noise 6종)
  configs/                     학습 7 run의 하이퍼파라미터
analysis/
  reproduce.py                 data/episode_outcomes.csv로부터 보고서의 모든 수치 재계산
  plot.py                      그림 1, 2, 3, 5, 6, 7 재생성
data/
  episode_outcomes.csv         평가 에피소드 2,941개의 결과 (seed, 방법, 체크포인트, 잡기 성공 여부)
  v3_noise_values.csv          최종 v3 정책 3개가 저장된 잡기 입력 24개에서 고른 noise 값 (그림 7)
  training_picks.csv           학습 중 잡기 에피소드 기록 (reward, 종료 원인)
  training_log.csv             학습 중 loss, Q값, 엔트로피 계수 (v2 run 이름은 s0·s1·s2)
  seeds/                       평가 seed 목록 (rb26, x24)
  noise_sensitivity_action_level.txt  noise에 따른 VLA 출력 변화량 (저장된 입력 22개)
models/                        최종 학습 정책 4개 (각 4.3MB)
figures/                       보고서 그림
results/reproduced.txt         reproduce.py 출력
```

## 7. 실행 방법

```bash
pip install -r requirements.txt        # Python 3.10+, CPU로 충분 (GPU가 있으면 SAC 학습이 빨라짐)
```

**A. SAC 구현 검증 (장난감 문제, 수 분)**

상황(state의 부호)에 따라 noise 8개 차원을 올바른 방향으로 밀어야 성공하는 문제다. 무작위 정책은 약 6% 성공한다.

```bash
python dsrl/agent_server.py --port 5621 --run-dir runs/toy --save-every 100000 \
       --stable-logp --grad-clip 10 --alpha-min 0.01 &
python dsrl/tests/toy_client.py --port 5621 --picks 800
# 기대: deterministic eval success ≈ 1.00 (무작위 0.06).
# 탐색 중 성공률(success(last 100))은 학습 속도에 따라 다르다: GPU 약 0.9, CPU 약 0.6 (업데이트 수가 적어서)
```

**B. 보고서 수치와 그림 재현**

```bash
python analysis/reproduce.py     # 결과표·통계 검정·학습곡선·50 seed 분석 → results/reproduced.txt
python analysis/plot.py          # figures/fig1, 2, 3, 5, 6, 7
```

**C. 학습된 정책 사용**

```python
from dsrl.load_policy import NoisePolicy
pol = NoisePolicy("models/sac_v3_seed0.pt")
w = pol(head_rgb, wrist_rgb, arm_state7, arm=0, qidx=0)   # (32,) → VLA 요청의 초기 noise로 사용
```

```bash
python dsrl/load_policy.py models/sac_v3_seed0.pt        # 무작위 입력으로 동작 확인
```

**D. 전체 흐름 실행 (로봇 없이, 1~2분)**

모의 시뮬레이터로 학습과 평가가 끝까지 도는지 확인한다. 연결 확인용이라 성공률 숫자에는 의미가 없다.

```bash
python environment/reward.py                                              # reward 판정 검사
python experiments/train.py --name demo --transitions 600 --sims 4        # 학습
python experiments/evaluate.py --name demo_policy --policy models/sac_v3_seed0.pt
python experiments/evaluate.py --name demo_default --suite default        # 기본 noise
python experiments/evaluate.py --name demo_rows --suite rows              # 무작위 noise 6종 + 결정성 확인
```

**E. 내 VLA와 시뮬레이터에 연결해서 학습·평가**
1. **VLA 서버:** 요청의 `noise`를 openpi `Policy.infer(obs, noise=...)`에 넘긴다 → [dsrl/openpi_noise_server_patch.py](dsrl/openpi_noise_server_patch.py)
2. **시뮬레이터:** [environment/pick_env.py](environment/pick_env.py)의 `Backend`(`reset`, `query`, `act`)를 구현한다. reward 판정은 [environment/reward.py](environment/reward.py)를 쓴다. 판정 없이 끝난 잡기는 자동으로 실패(0)로 처리된다.
3. **학습과 평가:**
   ```bash
   python experiments/train.py --config experiments/configs/v3_s0.json --backend mypkg.sim:MyBackend --sims 10
   python experiments/evaluate.py --name v3_seed0 --policy models/sac_v3_seed0.pt --backend mypkg.sim:MyBackend
   ```

## 8. 학습된 모델

| 모델 (클릭해서 다운로드, 각 4.3MB) | 설명 |
|---|---|
| [sac_v3_seed0.pt](models/sac_v3_seed0.pt) | SAC v3 최종 정책, RL seed 0 (약 6,000 transition 학습) |
| [sac_v3_seed1.pt](models/sac_v3_seed1.pt) | SAC v3 최종 정책, RL seed 1 |
| [sac_v3_seed2.pt](models/sac_v3_seed2.pt) | SAC v3 최종 정책, RL seed 2 |
| [sac_v3_context_free.pt](models/sac_v3_context_free.pt) | 관측 없는 비교 실험의 최종 정책 (학습 발산, 참고용) |

- **평가한 모든 체크포인트 45개** (v2·v3·관측 없음, 1k~6k): [Releases](../../releases)의 `models_all_checkpoints.zip` (172MB)

## 9. 포함하지 않은 것

- **VLA 체크포인트와 시뮬레이터 구동 코드(driver):** 아직 공개되지 않은 연구 코드베이스의 일부라서 넣지 않았다. 그래서 RoboTwin 실험 전체를 이 저장소만으로 다시 돌릴 수는 없다.
- **대신 넣은 것:**
  - 에이전트, RL 환경, 실험 스크립트: 연구 코드에 붙여 쓰던 부분을 연구 코드 없이 읽고 돌릴 수 있게 다시 정리한 것이다. 모의 시뮬레이터로 전체 흐름을 실행할 수 있다(§7-D)
  - 모든 평가 에피소드의 결과표와 학습 기록 (§6 `data/`): 보고서의 모든 수치와 통계를 재현할 수 있다
- **에피소드 결과표 열 설명** (`data/episode_outcomes.csv`):
  - `seed_set`: rb26 = 평가셋 26, x24 = 나머지 24
  - `experiment`: clean_rows / default_noise / sac_eval / random_noise_test / noise_size_control (noise 0, 작은 무작위 noise, 새 서버에서 같은 noise 재실행)
  - `method`, `run`, `checkpoint`, `condition`
  - `env_seed`
  - `handle_held`, `object_held`: 1 = 잡음
  - `*_probed`: 0 = 판정 전에 멈춤, 실패로 집계

## 10. 실험 환경과 계산량

- RTX PRO 6000 (Blackwell) GPU 2장. 시뮬레이터 렌더링, VLA 추론 서버, SAC 학습이 GPU를 공유했다.
- 학습 7 run에 약 14 GPU-시간, 평가에 별도로 약 6 GPU-시간(추정)이 들었다.

## 11. AI 도구 사용

구현에 AI 코딩 도구를 활용했다. 정확성은 다음으로 확인했다.
- 장난감 문제 테스트 (§7-A)
- 결정성 테스트 (같은 서버에서 같은 noise → 같은 궤적, 26/26)
- 결과 재현 스크립트 (§7-B)
- 강균묵이 결과 재현 스크립트로 보고서 수치를 다시 계산해 확인하고, 코드를 직접 읽고 검토했다.

## 참고문헌

- A. Wagenmaker et al., *Steering Your Diffusion Policy with Latent Space Reinforcement Learning*, CoRL 2025. arXiv:2506.15799
- T. Haarnoja et al., *Soft Actor-Critic Algorithms and Applications*, 2018. arXiv:1812.05905
- X. Chen et al., *Randomized Ensembled Double Q-Learning (REDQ)*, ICLR 2021
- D. Yarats et al., *Image Augmentation Is All You Need (DrQ)*, ICLR 2021
- Physical Intelligence, *π0.5* / openpi: https://github.com/Physical-Intelligence/openpi
- Y. Mu et al., *RoboTwin* (양팔 로봇 조작 벤치마크)
