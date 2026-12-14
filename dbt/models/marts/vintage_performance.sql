-- default rate by when the loan was issued and the borrower's FICO band: the table a credit team reads first
select
    issue_year,
    quarter(issue_date)                              as issue_quarter,
    issue_year || '-Q' || quarter(issue_date)        as vintage,
    fico_band,
    count(*)                                         as loans,
    sum(is_default)                                  as defaults,
    avg(is_default)                                  as default_rate,
    sum(loan_amount)                                 as volume
from {{ ref('fct_loans') }}
group by all
