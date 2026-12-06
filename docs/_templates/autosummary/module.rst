{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}

.. autosummary::
   :toctree:
{% for item in classes + functions + exceptions %}
   {{ item }}
{%- endfor %}
