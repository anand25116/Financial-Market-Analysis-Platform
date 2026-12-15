{% macro bronze_glob() -%}
{{ env_var('CREDIT_DATA_DIR', '../data') }}/bronze/loans/*/part.parquet
{%- endmacro %}
