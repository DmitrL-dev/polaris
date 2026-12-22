// A missing prediction can justify a real request using the resident's own
// funded food plan. A quote is a comparison, never authority or an ATP credit.
use super::super::budget::Quote;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
enum InquiryPrice {
    Buy,
    Unfunded,
    DelaysMeal,
    UsesReserve,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct UnknownOffer {
    tick: usize,
    from: usize,
    ordinary: Scene,
    candidate: Scene,
    lens: Lens,
    votes_before: [u32; 2],
    known_source: usize,
    estimated_yield: f64,
    atp_before: f64,
    direct: Quote,
    via: Quote,
    decision: InquiryPrice,
}

impl UnknownOffer {
    fn bought(&self) -> bool {
        self.decision == InquiryPrice::Buy
    }

    fn price(atp: f64, income: f64, direct: &Quote, via: &Quote) -> InquiryPrice {
        if !direct.funded || !via.funded {
            return InquiryPrice::Unfunded;
        }
        if via.harvest_tick > direct.harvest_tick {
            return InquiryPrice::DelaysMeal;
        }
        let after = |q: &Quote| {
            (atp + income - q.total_cost_half_before_income as f64 / 2.0).min(super::CAP)
        };
        if after(via) < atp.min(after(direct)) {
            InquiryPrice::UsesReserve
        } else {
            InquiryPrice::Buy
        }
    }
}

impl Memory {
    fn unknown_offer(
        &self,
        agent: &Agent,
        o: &Obs,
        view: ExecutorView,
        end: usize,
        ordinary: Scene,
        plan: &IntentProposal,
    ) -> Option<UnknownOffer> {
        let i = Sense::UnvisitedExit as usize;
        let lens = self.preferred[i];
        let known_source = plan.target?;
        let direct = plan.quote.as_ref()?;
        let income = agent.yield_est(agent.srcs.get(known_source)?.as_ref()?.kind);
        if !income.is_finite() || income <= 0.0 || plan.kind != IntentKind::Request {
            return None;
        }
        // Same public, undirected map and return-leg estimate as the resident's route policy.
        let (distance, _) = agent.bfs(known_source, &agent.adj);
        let atp_before = o.atp + super::BASE;
        let mut best: Option<UnknownOffer> = None;
        for &to in o.neigh {
            let candidate = Scene {
                motor: Motor::Travel,
                place: to,
                wear: view.uses,
            };
            let tally = self.groups[candidate.group(lens)][i];
            if tally.vote().is_some() {
                continue;
            }
            let Some(d) = distance[to].checked_add(1) else {
                continue;
            };
            let Some(via) = quote_observed_until(o, view, d, direct.harvest_tick as f64, end)
            else {
                continue;
            };
            let decision = UnknownOffer::price(atp_before, income, direct, &via);
            let rank = |answer, q: &Quote| {
                (
                    answer != InquiryPrice::Buy,
                    q.total_cost_half_before_income,
                    q.harvest_tick,
                )
            };
            if best
                .as_ref()
                .is_some_and(|other| rank(other.decision, &other.via) <= rank(decision, &via))
            {
                continue;
            }
            best = Some(UnknownOffer {
                tick: o.t,
                from: o.node,
                ordinary,
                candidate,
                lens,
                votes_before: [tally.yes, tally.no],
                known_source,
                estimated_yield: income,
                atp_before,
                direct: direct.clone(),
                via,
                decision,
            });
        }
        best
    }
}

/// Version 2: a test or a use pays the same price as an unknown probe.
fn affordable(
    agent: &Agent,
    o: &Obs,
    view: ExecutorView,
    end: usize,
    scene: Scene,
    plan: &IntentProposal,
) -> bool {
    let (Some(source), Some(direct)) = (plan.target, plan.quote.as_ref()) else {
        return false;
    };
    let Some(food) = agent.srcs.get(source).and_then(Option::as_ref) else {
        return false;
    };
    let income = agent.yield_est(food.kind);
    if !income.is_finite() || income <= 0.0 || plan.kind != IntentKind::Request {
        return false;
    }
    let (distance, _) = agent.bfs(source, &agent.adj);
    let via = match scene.motor {
        Motor::Travel => distance[scene.place]
            .checked_add(1)
            .and_then(|d| quote_observed_until(o, view, d, direct.harvest_tick as f64, end)),
        // One tick passes here. The food plan then starts from this node.
        Motor::Wait => super::super::budget::route_quote_until(
            end as u32,
            o.t as u32,
            (2.0 * o.atp) as u32,
            view.uses,
            distance[o.node].min(N) as u32,
            direct.harvest_tick as u32,
        )
        .ok()
        .map(|mut q| {
            q.total_cost_half_before_income += (2.0 * super::BASE) as u64;
            q
        }),
        _ => None,
    };
    via.is_some_and(|q| UnknownOffer::price(o.atp + super::BASE, income, direct, &q) == InquiryPrice::Buy)
}
