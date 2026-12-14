{% test dbt_expectations_free_length(model, column_name, length) %}
select {{ column_name }} from {{ model }} where length({{ column_name }}) <> {{ length }}
{% endtest %}
