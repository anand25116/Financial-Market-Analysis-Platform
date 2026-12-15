-- one row per loan with the model's inputs and an out-of-time split.
-- Nothing known only after issue (the outcome, payments) is in here except the label.
select
    loan_id, issue_month, issue_year,
    case when issue_year <= {{ var('train_last_year') }} then 'train'
         when issue_year = {{ var('valid_year') }} then 'valid'
         else 'test' end                       as split,
    loan_amount, annual_income, ln(annual_income + 1) as log_income, loan_to_income,
    dti, dti_unknown, fico, emp_length_years, emp_length_unknown,
    purpose, home_ownership, addr_state,
    is_default
from {{ ref('fct_loans') }}
