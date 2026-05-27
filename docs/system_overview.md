# System Overview

## Objective

Build a proactive operations loop from traceroute measurements:

- predict path lifetime as an operational prior
- detect early route changes and rank suspicious entities
- recommend low-risk recovery paths

## Notation Alignment

For destination `d` at time `t`:

- observed path: `p_d(t)=<v_1,...,v_m>`
- instance: `I_{d,i}=[s_{d,i}, e_{d,i})`
- lifetime: `L_{d,i}=e_{d,i}-s_{d,i}`
- age: `A_d(t)=t-s_{d,i}`
- true remaining: `R_d(t)=e_{d,i}-t`
- predicted remaining: `Rhat_d(t)=f(x_d(t))`
- true time to next change: `Delta_d(t)=t_d^+-t`
- anomaly score: `S_d(t)=(Rhat_d(t)+eps)/(Delta_d(t)+eps)`
- anomaly if `S_d(t)>=theta`

RCA candidates:

- `Nplus_d(t)` new nodes
- `Eplus_d(t)` new links
- `B_d(t)` divergence boundary
- `C_d(t)=Nplus_d(t) ∪ Eplus_d(t) ∪ B_d(t)`
- ranking `Pi_d(t)=Rank(C_d(t))`

Recovery objective:

- candidate set `Q_d(t)`
- `J_d(q,t)=lambda1*RiskNode + lambda2*RiskLink + lambda3*Novelty - lambda4*Reliability`
- choose `q_d^*(t)=argmin_q J_d(q,t)`

## Module A: Predictive Lifetime Modeling

- Build rolling topology snapshots `G(t)` from ASN paths.
- Learn node topology embeddings via GraphSAGE-style self-supervised encoder.
- Encode node RTT histories with temporal encoder (transformer if available, lite fallback otherwise).
- Mean-pool node embeddings along current path to get `g_d(t)`.
- Build statistical features `s_d(t)` from historical route instances.
- Fuse `x_d(t)=[g_d(t)||s_d(t)]` and train RandomForest to predict `Rhat_d(t)`.

## Module B: Structured Anomaly + RCA

- Compute `S_d(t)` and trigger anomaly candidates.
- Build strict evidence schema per event.
- Compute per-candidate feature vectors `phi(c,t)`.
- Apply deterministic 8-rule ranking and constrained LLM/mocked reasoning.
- Export anomaly decisions, severity, rankings, and rationales.

## Module C: Risk-Aware Recovery

- Build historical path repository with reliability scores.
- Retrieve candidate recovery paths by destination and path similarity.
- Score candidates using risk, novelty, and reliability.
- Support hard avoidance and soft penalty.
- Export top-k recovery recommendations and explanations.
