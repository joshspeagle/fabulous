{{ fullname | escape | underline }}

.. automodule:: {{ fullname }}

.. autosummary::
   :toctree:
{% for item in classes + functions %}
   {{ item }}
{%- endfor %}
