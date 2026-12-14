-- no training loan is issued after any validation loan, and no validation loan after any test loan
with r as (select split, min(issue_month) lo, max(issue_month) hi from {{ ref('model_features') }} group by 1)
select * from r t, r v where t.split = 'train' and v.split = 'valid' and t.hi >= v.lo
union all
select * from r v, r t where v.split = 'valid' and t.split = 'test' and v.hi >= t.lo
