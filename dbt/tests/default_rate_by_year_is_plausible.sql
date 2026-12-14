{{ config(severity='warn') }}
-- a yearly default rate outside 5-40% almost always means a broken label, not a real change
select issue_year, avg(is_default) as rate, count(*) as loans
from {{ ref('fct_loans') }}
group by 1
having count(*) >= 1000 and (avg(is_default) < 0.05 or avg(is_default) > 0.40)
