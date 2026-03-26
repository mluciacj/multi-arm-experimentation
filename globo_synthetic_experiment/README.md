
# Globo synthetic churn experiment

Synthetic retention experiment with significant size and built-in heterogeneous treatment effects.

## Scale
- Customers in master base: 120,000
- Daily scoring snapshots: 1,800,000
- Eligible customers in experiment: 67,653

## Arms
- control
- email_marketing
- discount_offer
- personalized_reco

## Intended behaviors in the data
- Discounts help high-risk, low-engagement, basic-plan users.
- Personalized recommendations help mid-risk, engaged, premium users.
- Some low-risk, high-engagement, premium users show little or no lift.
- Discount economics are more mixed at 90 days because incentive cost remains material.
- Contamination exists through overlapping campaigns.

## Suggested workflow
1. Freeze scores at assignment date.
2. Build strata from decile, engagement, and plan.
3. Compare arms overall and by segment.
4. Compare churn reduction vs retained margin.
5. Re-run analysis excluding contamination cases.

