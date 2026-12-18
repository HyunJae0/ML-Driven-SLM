## introduction

language model의 mathematical reasoning ability를 향상시키기 위해 제안된 promising methods 중 하나는 모델이 생성한 오답 풀이와 오류 정보를 기반으로 학습 데이터를 생성하는 것이다.  

LEMA는 모델이 생성한 잘못된 reasoning path에 대해 stronger model이 오류 위치와 오류 원인을 식별하고 교정한 데이터를 생성하여 SFT에 활용한다. LEMMA는 모델의 오류 유형을 분석하고 이를 기반으로 다양한 오답 풀이를 증강하며, 오답 풀이에서 올바른 풀이로 이어지는 reflection trajectory를 생성하여 모델의 self-correction 능력을 학습시킨다. Self-Error-Instruct는 모델의 오답 사례에서 공통적인 오류 유형을 식별한 뒤 각 오류 유형을 겨냥한 학습 데이터를 합성하고 선별한다.

이와 같은 접근은 mathematical reasoning ability를 향상시킬 수 있음을 보여주었다. 그러나 자원이 제한된 환경에서 이를 SLM에 적용할 때 몇 가지 고려해야 할 문제가 있다.

**첫째, 데이터 생성에 요구되는 비용**이다. 기존의 대표적인 오류 기반 데이터 합성 연구들은 주로 GPT-4, GPT-4o와 같은 powerful commercial models을 teacher models로 활용하기 때문에 데이터 생성에 높은 비용이 수반된다. 

둘째, **강력한 teacher model이 생성한 training data가 반드시 small student model에 효과적인 것은 아니다.** small student models은 larger models이 생성한 길고 복잡한 풀이를 잘 소화하지 못한다. Small Models Struggle to Learn from Strong Reasoners에서는 3B 이하의 students이 stronger teacher의 long CoT로 SFT될 때 오히려 성능이 떨어질 수 있으며, 불필요하게 긴 추론 과정이 student model에 전이될 수 있음을 보여주었다. 그래서 이러한 문제를 완화하기 위해 long CoT와 short CoT를 혼합해서 사용할 것을 제안했다.

이러한 점들은, 특히 가용 자원이 제한된 개인 사용자가 고비용의 teacher model에 의존하는 기존 접근법을 그대로 적용하기 어렵게 만든다. **비교적 저렴한 외부 teacher model을 활용하면서도 student model의 능력 수준에 부합하는 효과적인 학습 데이터를 생성할 수 있는 접근법이 필요하다.**

이에 student model의 **reasoning process에서 부족한 개념을 식별하고, 해당 개념에 대한 이해를 보완할 수 있는 학습 데이터를 생성하여 student model을 학습시키는 접근법을 제안**한다.

student model이 specific problem을 해결하지 못했을 때, **correct solution을 제공하는 것뿐만 아니라 concepts required to solve the problem을 식별하고 이를 보완하는 것이 mathematical reasoning ability 향상에 기여할 수 있다고 가정**한다.


기존의 error-driven 연구들은 모델이 생성한 incorrect solutions을 교정하거나, 관찰된 observed errors을 중심으로 additional training data를 생성하는 데 주로 초점을 맞추었다. 제안하는 접근법 역시 모델의 erroneous behavior를 출발점으로 삼지만, 관찰된 오류 자체보다는 문제 해결에 필요한 mathematical concepts 중 student model이 충분히 이해하지 못한 개념에 주목한다.

MathScale과 KPMath는 수학적 개념과 지식을 활용하여 새로운 문제를 생성한다는 점에서 이 방법과 유사하다. 그러나 이들 연구는 기존 문제에서 추출한 개념과 지식을 데이터 생성의 재료로 활용하는 반면, student model의 개념 이해에 대한 평가 결과를 바탕으로 teacher model이 해당 개념을 보완하기 위한 practice problem을 생성한다는 점에서 차이가 있다. 

구체적으로, student는 각각의 수학 문제의 해결에 필요하다고 판단한 개념을 직접 서술하고, teacher는 해당 개념 설명의 정확성을 평가한다. 이후 개념 설명에 오류가 있다고 판정된 문제를 바탕으로 teacher가 연습문제를 생성하되, 각 연습문제의 풀이는 학생 모델의 취약한 개념과 관련 지식을 직접적으로 다루면서도 간결하게 구성한다.

문헌을 확인한 범위에서, 학생 모델이 직접 서술한 개념 설명의 정확성을 평가하고, 그 진단 결과를 바탕으로 concept-focused practice problems을 생성하여 학습하는 일련의 과정을 반복적으로 수행한 접근법은 확인하지 못했다.


## 2. Method

이러한 설계는 인간이 수학을 학습하는 과정에서 착안하였다. 학생이 특정 수학 문제를 해결하지 못했을 때, 해당 문제의 올바른 풀이를 알려주는 것뿐만 아니라 문제 해결에 필요한 개념 중 무엇을 충분히 이해하지 못하고 있는지 파악하는 것도 중요하다. 개념 연습 문제를 통해 관련 개념을 다시 학습하여 기존의 취약점이 개선되었는지 확인할 수 있다. 

이러한 과정을 언어 모델의 학습에 적용한다. teacher는 student model이 직접 서술한 개념 설명을 진단하여 취약점을 파악하고, 해당 문제 해결에 필요한 개념 연습문제를 생성한다. 그런 다음, teacher가 생성한 연습문제로 student model을 학습시키고 학습된 모델의 개념 설명을 다시 평가하여 개선 여부를 확인한다. 

진단에 사용할 original problems의 집합을 $\mathcal{D}=\{(q_j,\;a_j)\}_{j=1}^{N}$라고 하자. 여기서 $q_j$ 는 problem, $a_j$ 는 $q_j$ 에 대응되는 answer이다. 매 iteration마다 학습된 student model을 대상으로, 전체 문제를 다시 진단한다. 실험에서는 [GSM8K](https://huggingface.co/datasets/openai/gsm8k)의 train set에 있는 7,473 problems을 사용한다.

iteration $i$ 의 student model을 $\mathcal{M}_S^{(i)}$로 표기한다. 학습되지 않은 original student는 $\mathcal{M}_S^{(0)}$ 이다.

teacher model은 $\mathcal{M}_T$ 하나이며, 서로 다른 프롬프트를 통해 student model이 서술한 개념 설명에 대한 채점과 연습문제 생성, 두 역할을 수행한다.

$$
\mathcal{G}(\cdot)=\mathcal{M}_T(\cdot\;;\;\pi_{g}),
\qquad
\mathcal{T}(\cdot)=\mathcal{M}_T(\cdot\;;\;\pi_{p})
$$

여기서 $\mathcal{G}$는 개념 설명의 오류를 판정하는 grader이고, $\mathcal{T}$는 연습문제를 생성하는 generator이다. $\pi_g$와 $\pi_p$는 각 역할에 사용하는 프롬프트다. 

student model에는 문제 해결에 필요한 개념을 서술하게 하는 프롬프트 $\pi_c$와 문제 풀이를 위한 프롬프트 $\pi_s$를 사용한다.$\pi_c$는 문제 해결에 필요한 개념과 각 개념이 필요한 이유를 설명하도록 요청하며, 계산을 수행하거나 final answer를 제시하지 않도록 지시한다. $\pi_s$는 학습된 모델의 성능을 평가하기 위해 사용되며 step-by-step solution과 final answer를 생성하도록 요청한다. 

### 2.1 Conceptual Understanding Assessment

iteration $i$ 에서 student model이 problem $q_j$ 를 풀기 위해 필요한 개념들이 무엇인지 서술한 내용을 $c_j^{(i)}$라고 하자.

$$
c_j^{(i)}=\mathcal{M}_S^{(i)}\!\left(q_j\;;\;\pi_c\right)
$$

teacher가 problem $q_j$, iteration $i$에서의 $c_j^{(i)}$, answer $a_j$를 입력받아 concept error 여부를 판정한다.

$$
e_j^{(i)}=\mathcal{G}\!\left(q_j,\;c_j^{(i)},\;a_j\right)\in\{0,1\}
$$

$e_j^{(i)}=1$ 은 student가 $q_j$를 풀기 위해 필요한 개념 중 일부를 빠뜨렸거나 잘못 서술했다는 판정이다. 

iteration $i$ 에서 concept error가 판정된 problem들의 index 집합을 $\mathcal E_i=\{j:e_j^{(i)}=1\}$로 정의한다.

### 2.2 Concept-targeted Practice Problem Generation for Each Required items

종료 조건에 해당하지 않으면, $j\in\mathcal E_i$인 모든 문제에 대해 teacher가 연습문제를 생성한다. 생성 대상에는 이전 iteration부터 계속 오류가 있었던 문제와 새롭게 오류가 발생한 문제가 모두 포함된다.

generator는 original problem과 reference answer를 입력받아 problem-solving에 필요한 모든 mathematical concepts을 확인한다. 여기에는 단순 개념뿐 아니라 조건, 공식, 수학적 관계 등이 포함된다. 이들을 통틀어 required items라고 부른다.

teacher가 iteration $i$에서 문제 $q_j$를 해결하기 위해 필요하다고 판단한 required mathematical items의 수를 $K_j^{(i)}$라고 하자. 각 item에 대해 연습문제 한 개와 간결한 풀이 한 개를 생성하도록 요청한다. 생성 결과에서 각 item과 그에 대응하는 문제 및 풀이를 묶으면 다음과 같이 표현할 수 있다. 

$$
\mathcal T(q_j,a_j)=
\left(
\{r_{j,k}^{(i)}\}_{k=1}^{K_j^{(i)}},
\{(\tilde q_{j,k}^{(i)},\tilde s_{j,k}^{(i)})\}_{k=1}^{K_j^{(i)}}
\right),
\qquad j\in\mathcal E_i.
$$

$r_{j,k}^{(i)}$는 $k$번째 required (mathematical) item, $\tilde q_{j,k}^{(i)}$는 해당 item을 연습하도록 생성된 연습문제, $\tilde s_{j,k}^{(i)}$는 그 연습문제의 final answer를 포함한 concise solution이다.

이때 $r_{j,k}^{(i)}$는 original problem과 수치 및 지문의 맥락을 달리하도록 하고, $\tilde s_{j,k}^{(i)}$는 정답을 정당화하는 steps을 포함하면서 간결하고 해당 concept을 직접적으로 다루도록 작성하게 한다. 비교 실험을 위해 teacher에게 concept의 정의와 해당 concept이 연습문제 해결에 필요한 이유도 함께 생성한다. 

생성 대상은 오류가 발견된 문제의 문제 해결에 필요한 모든 math items이다. 이는 **student가 부족한 수학적 지식을 보완하는 동시에, 이미 이해하고 있는 math items에 대한 학습도 진행하여 catastrophic forgetting을 완화하기 위한 설계**이다. 

### 2.3 Practice Problem Selection and Training Data Accumulation

동일한 original problem에 대해 여러 iteration에 걸쳐 연습문제를 생성하면, 이전에 생성한 문제와 비슷한 문제 및 풀이가 생성될 수 있다. 이를 처리하기 위해 새로 생성한 후보와 중복 검사 후 학습에 채택한 예시를 대상으로 중복 검사를 수행한다. 

iteration $i$에서 생성한 연습문제 및 풀이에 original problem의 인덱스 $j$를 붙여 다음과 같이 표기한다.

$$
x_{j,k}^{(i)}=
\left(j,\tilde q_{j,k}^{(i)},\tilde s_{j,k}^{(i)}\right).
$$

이번 iteration에서 처리할 후보들의 인덱스 쌍 $(j,k)$을 실제 처리 순서대로 나열한 목록을 $I_i$라고 하자. 원문제는 $j\in\mathcal E_i$이고, $1\le k\le K_j^{(i)}$이다. 응답을 파싱할 수 없거나 문제 또는 풀이가 누락된 항목은 후보에서 제외한다. 이번 회차의 후보 목록은 다음과 같다.

$$
\mathcal P_i^{\mathrm{raw}}
=
\left[x_{j,k}^{(i)}\right]_{(j,k)\in I_i}.
$$

$\mathcal P_i$는 이 후보 중 중복 검사를 통과해 **이번 회차에 새로 채택한 examples의 목록**이고, $\mathcal S_i$는 iteration $i$까지 채택한 entire training example의 목록이다.

$$
\begin{aligned}
\mathcal S_{0} &= [\,],\\
\mathcal P_i &= \operatorname{Dedup}
   \left(\mathcal P_i^{\mathrm{raw}} \mid \mathcal S_{i-1}\right),\\
\mathcal S_i &= \mathcal S_{i-1}\oplus\mathcal P_i.
\end{aligned}
$$

첫 iteration을 시작하기 전에는 아직 학습에 사용할 연습문제가 없다: $\mathcal S_{0}=[\,]$

이후에는 새로 생성한 연습문제와 풀이를 순서대로 하나씩 확인한다. 같은 original problem에서 생성하여 이미 보관 중인 예시와 중복되면 제외하고, 중복되지 않으면 iteration $i$의 학습 데이터 $\mathcal P_i$에 추가한다. $\operatorname{Dedup}(\mathcal P_i^{\mathrm{raw}}\mid\mathcal S_{i-1})$는 이 선별 과정을 나타낸다. 선별이 끝나면 기존 학습 데이터 $\mathcal S_{i-1}$에 새로 채택한 데이터 $\mathcal P_i$를 추가하여 $\mathcal S_i$를 만든다. 

중복 비교는 동일한 original problem에서 파생된 예시로 한정한다. 서로 다른 original problem에서 생성한 예시끼리는 비교하지 않는다.

동일한 original problem에서 생성한 새 후보와 기존 예시가 다음 세 조건을 모두 만족하면 중복으로 판단하여 새 후보를 제외한다. $\tilde a$는 생성된 풀이에서 추출한 final answer이다.

$$
\begin{aligned}
\operatorname{sim}(\tilde q,\tilde q') &\ge 0.9,\\
\operatorname{sim}(\tilde s,\tilde s') &\ge 0.9,\\
\operatorname{norm}(\tilde a) &= \operatorname{norm}(\tilde a').
\end{aligned}
$$


풀이를 함께 비교하는 이유는 동일한 문제에 대한 다양한 풀이 전략을 보존하기 위해서다. 예를 들어 $2-1$을 직접 계산할 수도 있고, $2+(-1)$로 바꾸어 덧셈으로 계산할 수도 있다. 문제 지문만 비교하면 이처럼 서로 다른 접근을 담은 풀이도 제거될 수 있다. 따라서 지문이 같더라도 풀이 유사도가 0.9 미만이면 두 예시를 모두 유지한다. 다양한 풀이를 학습하는 것이 모델이 활용할 수 있는 해결 전략의 범위를 넓힐 수 있다는 가정에 따른 설계다.

아래는 `GSM8K_train.1`에서 생성된 실제 예시다. Iteration 0과 1의 지문 유사도는 0.975, 풀이 유사도는 0.912였다.

| Iteration | Practice problem | Solution | 처리 결과 |
|---|---|---|---|
| 0 | A chef works for 75 minutes preparing a meal. How many hours did the chef work? | 75 minutes ÷ 60 = 1.25 hours. | 채택 |
| 1 | A chef works for 90 minutes preparing a meal. How many hours did the chef work? | 90 minutes ÷ 60 = 1.5 hours. | 채택 |
| 2 | A chef works for 75 minutes preparing a meal. How many hours did the chef work? | 75 minutes ÷ 60 = 1.25 hours. | 중복으로 제외 |

두 유사도가 모두 0.9를 넘었지만 75분과 90분의 변환 결과가 각각 1.25와 1.5이므로 두 예시를 모두 채택한다. Iteration 2에서 75분 문제가 동일한 풀이와 함께 다시 생성되었을 때는 세 조건을 모두 만족하여 제외시킨다. 

### 2.4 Iterative SFT from the Original Student Model

각 iteration에서 지금까지 수집한 전체 학습 예시 $\mathcal S_i$를 사용하여 student model을 학습시킨다.

$$
\mathcal M_S^{(i+1)}
=
\operatorname{SFT}\left(\mathcal M_S^{(0)};\mathcal S_i\right).
$$

SFT의 입력은 풀이 프롬프트 $\pi_s$와 연습문제 $\tilde q$이며, completion은 teacher model의 풀이 $\tilde s$이다. loss는 completion token에만 적용한다. 

각 SFT에서는 original student model $\mathcal M_S^{(0)}$을 불러오고 LoRA adapter를 새로 초기화한다. base model의 가중치를 고정한 채 새 adapter만 학습한다. 매 iteration마다 original student model에서 다시 학습하는 목적은 catastrophic forgetting의 발생 가능성을 줄이기 위함이다. 

학습을 마친 $\mathcal M_S^{(i+1)}$로 next iteration에서 $\mathcal D$ 전체를 다시 진단한다. 이 진단 결과가 새로운 연습문제의 생성 대상을 결정한다. 따라서 이전 모델은 다음 학습 데이터의 구성에 영향을 준다. 


직전 iteration에서 concept error가 있었으나 이번에는 오류가 없다고 판정된 문제를 "recovery"로 분류한다. 해당 문제의 인덱스 집합은 다음과 같다.

$$
\mathcal R_i=\mathcal E_{i-1}\setminus\mathcal E_i.
$$

recovery rate $r_i$는 이전 iteration에서는 concept error가 true였지만, 학습 후 current iteration에서 true로 바뀐 문제의 비율이다.

$$
r_i=\frac{|\mathcal R_i|}{|\mathcal E_{i-1}|},
\qquad i\ge1.
$$


반대로 직전에는 올바른 concept을 서술했지만, 이번에는 error가 발생한 문제들을 "forgetting"으로 분류한다. 해당 문제의 인덱스 집합은 다음과 같다.

$$
\mathcal L_i=\mathcal E_i\setminus\mathcal E_{i-1}.
$$

iteration $i$에서 개념 설명에 error가 없다고 판정된 문제의 인덱스 집합을 다음과 같다고 하자. 

$$
\mathcal C_i=\{1,\ldots,N\}\setminus\mathcal E_i
$$

아래의 $d_i$는 직전에 error가 없었던 문제 중 이번에 forgetting이 발생한 문제의 비율이다.

$$
d_i=\frac{|\mathcal L_i|}{|\mathcal C_{i-1}|}.
$$

iteration 0에서는 이전 시점에 대한 결과가 없으므로 두 비율을 계산하지 않는다.

student가 concept error 없이 설명한 문제의 개수와 그 비율의 변화는 각각 다음과 같이 정의한다. 

$$
|\mathcal C_i|-|\mathcal C_{i-1}|=|\mathcal R_i|-|\mathcal L_i|,
$$

$$
\Delta\operatorname{Acc}_i=
\frac{|\mathcal R_i|-|\mathcal L_i|}{N}.
$$

각 iteration에서는 student model의 개념 설명을 평가한 뒤, 연습문제를 더 생성하고 학습을 계속할지 결정한다. 구체적으로, 다음 세 조건을 순서대로 확인하며, 하나라도 해당하면 새로운 연습문제를 생성하지 않고 iterative process를 종료한다.
1. **이전에 발견한 errors이 충분히 개선되지 않은 경우.** 이전 시점의 결과에서 concept error가 있었던 문제 중 이번 시점의 진단에서 recover된 문제의 비율이 5% 미만이면 종료한다. $r_i<\tau=0.05$가 되면 종료한다. $\tau$는 이 단계에서만 사용하는 하이퍼파라미터이다. 
2. **student model이 모든 문제에 대해 올바르게 개념 설명을 작성한 경우** grader가 모든 original problem에 대해 concept error가 없다고 판단할 경우 종료한다.
3. **학습 후 세 번 연속으로 기존의 가장 좋은 결과보다 나아지지 않은 경우.** 3회 이상 진행했는데, 기존의 가장 좋았던 기록보다 errors의 개수가 감소하지 않으면 종료한다. iteration 도중에 기존 기록보다 errors 개수가 적은 결과를 얻으면, 그 값을 새 기준으로 삼아서 진행한다. 

### 2.5 Final Data Selection and Model
위의 종료 조건에 의해 process가 종료된 경우, errors 개수가 가장 적었던 시점의 누적 데이터를 최종 학습 데이터로 사용한다. 
 
실험에서는 두 가지 학습 설정을 사용한다. 연습 문제의 풀이만 학습한 모델을 $F_{v1}$. 문제 해결에 필요한 개념의 정의와 해당 개념이 필요한 이유, 그리고 풀이를 함께 학습한 모델을 $F_{v2}$로 정의한다. 이는 풀이뿐만 아니라 개념에 대한 명시적인 설명을 추가로 학습하는 것이 student 성능에 어떠한 영향을 미치는지 비교하기 위함이다.


## 3. Experimental Setup


| 항목 | 설정 |
|---|---|
| Original student model $\mathcal M_S^{(0)}$ | Qwen2.5-0.5B-Instruct |
| Teacher model $\mathcal M_T$ | gpt-4o-mini-2024-07-18 |
| Teacher 호출 방식 | OpenAI Batch API |
| Original problems $\mathcal D$ | GSM8K train set |
| 모델 성능 평가 | GSM8K test set |
| 학습 방식 | LoRA |
| LoRA rank / alpha / dropout | 8 / 8 / 0.05 |
| LoRA target modules | `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj` |
| Epochs / learning rate | 1 / $5\times10^{-5}$ |
| Batch size / gradient accumulation | 4 / 4 |
| Optimizer / scheduler | AdamW / cosine |
| Warmup ratio | 0.1 |
| Precision | bfloat16 |
| decoding | greedy |
| Max sequence length | 512 tokens, [EOS] token 없이 응답이 잘리면 1,024로 재생성 |
| Grader / generator temperature | 0.0 / 0.2 |
| Recovery threshold / patience | 0.05 / 3 |
| Maximum number of iterations | 10 |

$\mathcal{M}_T$ 는 `gpt-4o-mini`를 사용한다. 해당 모델의 토큰 단가는 입력 100만 토큰당 $0.15, 출력 100만 토큰당 $0.60이다. 여기에 OpenAI의 Batch API를 사용하면 입력 $0.075, 출력 $0.30가 된다.

## 4. Results

아래 표는 GSM8K training set에서 측정한 결과이다. 표의 Concept Error False와 Concept Error True는 각각 grader가 concept error를 `false`와 `true`로 판정한 문제 개수이다.  

| Iteration | Concept Error False | Concept Error True | recovery rate | forgetting rate |
|---|---:|---:|---:|---:|
| 0 | 1,863 | 5,610 | — | — | — | — |
| 1 | 905 | 6,568 | 10.43% | 82.82% |
| 2 | 834 | 6,639 | 7.90% | 65.19% | 
| 3 | 906 | 6,567 | 7.83% | 53.72% | 

첫 학습 이후 585개가 recover되었지만, 1,543개의 문제에서 forgetting이 발생했다. 모든 iteration에서 recovery rate는 모두 5% 이상이지만, 이는 기존에 맞히던 상당수의 문제에서 forgetting이 발생한 다음 얻어진 recovery 결과이다. forgetting 개수가 iteration 0보다 많은 상태가 3회 연속 이어졌기 때문에 process를 종료했다.

최소 오류 수를 기록한 시점은 iteration 0이며, 이때 수집한 examples의 총 개수는 16,343개이다. 이 데이터를 사용하여 $F_{v1}$와 $F_{v2}$를 학습시키고 test set에서 평가한 결과는 다음과 같다.

| Model | # of Correct | Accuracy |
|---|---:|---:|---:|
| Original student model $\mathcal M_S^{(0)}$ | 593 | 44.96% | 
| $F_{v1}$ | 449 | 34.04% | 
| $F_{v2}$ | 407 | 30.86% |

학습 후 모델의 성능은 original model보다 크게 하락했으며, $F_{v2}$는 $F_{v1}$보다 하락 폭이 더 확대됐다. 이는 학습 후, 일부 concept error를 recover한 효과보다 기존에 맞히던 문제에서 발생한 forgetting의 영향이 더 컸음을 시사한다.


## 5. Limitations
student model이 학습한 completion은 teacher가 작성한 간결한 풀이였다. $\mathcal S_0$ 풀이의 평균 길이는 19.6단어이다. GSM8K test 응답의 평균 길이는 original student model의 186.8단어에서 $F_{v1}$ 44.7단어, $F_{v2}$ 88.7단어로 크게 줄었다. 이는 학습된 모델이 학습 데이터에 나타난 짧은 풀이 형식을 따른 결과로 보여진다. 그러므로, 성능 하락에는 풀이 단계의 축소가 크게 영향을 미쳤을 가능성이 있다.

또한, 각 연습문제는 하나의 required concept만을 다루도록 구성되어 있어 여러 개의 concept을 결합해 적용하는 능력을 충분히 기르기 어렵다.  그러나 GSM8K 문제를 step-by-setp으로 해결하려면 multiple reasoning steps이 필요하고 각 step이 올바르게 연결되어야 한다. 그리고 연습문제의 기반이 된 학학생이 틀린 concept의 대부분은 단순 덧셈과 같은 기본 연산이었다. 즉, single step의 계산만으로 풀 수 있는 연습문제가 많이 생성되었다. 그 결과 연습문제는 원래 문제의 수준을 유지하지 못하고, 지나치게 단순한 문제에 치우치게 되었다.

각 iteration에서는 진단 결과를 바탕으로 학습 데이터를 확장하는데, 이때 오류로 판정된 모든 문제에 대해 연습문제를 새로 생성한다. 따라서 여러 iteration에 걸쳐 반복해서 틀린 문제일수록, 그에 대응하는 연습문제가 누적 데이터에서 차지하는 비중도 커진다. 즉, concept의 중요도나 난이도를 반영한 결과가 아니라, 단순히 반복해서 틀렸다는 이유만으로 특정 문제의 비중이 높아지는 구조이다. 중복 제거도 동일한 problem 안에서만 이루어지기 때문에, 서로 다른 문제에서 생성된 유사한 연습문제가 누적되었을 가능성이 크다.


## Appendix

### Examples of Model Responses Before and After Training

아래 두 예시는 학습이 정답 여부에 미친 서로 다른 영향을 보여준다. 첫 번째 예시는 original student model이 틀렸던 문제를 $F_{v1}이 맞힌 경우이고, 두 번째 예시는 원래 맞혔던 문제를 $F_{v1}이 잘못된 개념을 적용해 틀린 경우이다.

**Problem**
```
Liam is 16 years old now. Two years ago, Liam’s age was twice the age of Vince. How old is Vince now?
```
**Before — original student, incorrect**
```
To determine Vince's current age, we can set up an equation based on the information given.

Let \( V \) represent Vince's current age.

Two years ago, Liam's age was \( 16 - 2 = 14 \).

According to the problem, two years ago, Liam's age was twice Vince's age at that time. Therefore, we can write the equation:

\[ 14 = 2V \]

Now, solve for \( V \):

\[ V = \frac{14}{2} \]
\[ V = 7 \]

So, Vince is currently 7 years old.
```

**Reference answer:** `9`

**After — $F_{v1}$, correct**
```text
Let V be Vince's current age. The equation is: L - 2 = 2(V - 2). Substituting L = 16 gives: 16 - 2 = 2(V - 2) => 14 = 2V - 4 => 18 = 2V => V = 9. Thus, Vince is currently 9 years old.

The final answer is \boxed{9}
```
학습 전에는 Vince의 현재 나이 $V$를 2년 전 나이로 사용했다. 학습 후에는 두 사람 모두의 2년 전 나이를 구해 $16-2=2(V-2)$라는 식을 세웠다.

---

**Problem**
```text
Gary likes to walk around the edge of the local park, which is a rectangle that measures 1.5 miles by 6 miles. If he walks at 3 miles/hour, how many hours does he spend walking?
```

**Reference answer:** `5`

**Before — original student, correct**
```text
To determine how long Gary spends walking around the edge of the park, we need to follow these steps:

1. **Calculate the perimeter of the rectangular park:**
   The formula for the perimeter \( P \) of a rectangle is:
   \[
   P = 2 \times (\text{length} + \text{width})
   \]
   Given the length is 6 miles and the width is 1.5 miles, we substitute these values into the formula:
   \[
   P = 2 \times (6 + 1.5) = 2 \times 7.5 = 15 \text{ miles}
   \]

2. **Determine the time it takes to walk the entire perimeter:**
   Gary walks at a speed of 3 miles per hour. To find out how long it takes him to walk 15 miles, we use the formula:
   \[
   \text{Time} = \frac{\text{Distance}}{\text{Speed}}
   \]
   Substituting the distance and speed into this formula gives:
   \[
   \text{Time} = \frac{15 \text{ miles}}{3 \text{ miles per hour}} = 5 \text{ hours}
   \]

Therefore, Gary spends \(\boxed{5}\) hours walking around the edge of the park.
```

**After — $F_{v1}$, incorrect**
```text
Total distance = length × width = 1.5 miles × 6 miles = 9 miles. Time spent = total distance / speed = 9 miles / 3 mph = 3 hours.

The final answer is \boxed{3}
```

학습 전에는 공원 가장자리를 걷는 거리를 직사각형의 둘레 $2(6+1.5)=15$ mile로 구했다. 학습 후에는 둘레 대신 넓이 공식을 사용해 $1.5\times6=9$로 거리를 구했다. 또 넓이의 단위인 제곱마일을 거리 단위인 mile로 잘못 적었다.

---

