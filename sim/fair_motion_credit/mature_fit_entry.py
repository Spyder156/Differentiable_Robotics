"""Map the mature fit's plotting helper to the exact existing source-PCA implementation."""
import runpy
import learning

if hasattr(learning,'display_projection'):
    assert learning.display_projection is learning.source_display_projection
else:
    learning.display_projection=learning.source_display_projection
runpy.run_module('mature_train',run_name='__main__')
