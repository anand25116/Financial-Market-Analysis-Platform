-- the loan book has no gap: every month between the first and last loaded month has loans
with bounds as (select min(issue_date) as lo, max(issue_date) as hi from {{ ref('fct_loans') }}),
months as (select unnest(generate_series(lo, hi, interval 1 month))::date as m from bounds),
have as (select distinct issue_date from {{ ref('fct_loans') }})
select m as missing_month from months where m not in (select issue_date from have)
