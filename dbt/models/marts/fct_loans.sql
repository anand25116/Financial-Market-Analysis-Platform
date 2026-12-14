{{ config(materialized='incremental', unique_key='issue_month', incremental_strategy='delete+insert') }}
-- the loan book, loaded one issue month at a time. Each run replaces every month that was landed
-- (or re-landed) in bronze since the last run, and leaves the rest alone, so re-running a load never
-- duplicates loans and a corrected month replaces the old one.
select
    loan_id, issue_month, issue_date, issue_year,
    loan_amount, annual_income, dti, dti_unknown, fico,
    emp_length_years, emp_length_years is null as emp_length_unknown,
    purpose, home_ownership, addr_state, zip3,
    loan_amount / nullif(annual_income, 0)       as loan_to_income,
    case when fico < 660 then '<660' when fico < 680 then '660-679' when fico < 700 then '680-699'
         when fico < 720 then '700-719' when fico < 750 then '720-749' else '750+' end as fico_band,
    is_default,
    _loaded_at
from {{ ref('stg_loans') }}
{% if is_incremental() %}
where issue_month in (
    select distinct issue_month from {{ ref('stg_loans') }}
    where _loaded_at > (select max(_loaded_at) from {{ this }})
)
{% endif %}
