import os
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
from typing import List, Dict, Any

class Assembler:
    async def process(self, cells_data: List[Dict[str, Any]], working_dir: str = None) -> Dict[str, Any]:
        """
        Assembles the notebook from cell data and executes it so that outputs are preserved.
        """
        notebook = nbformat.v4.new_notebook()
        
        # Set notebook metadata
        notebook.metadata.kernelspec = {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        }

        # Add cells
        for cell in cells_data:
            if cell["type"] == "markdown":
                nb_cell = nbformat.v4.new_markdown_cell(cell["source"])
            elif cell["type"] == "code":
                nb_cell = nbformat.v4.new_code_cell(cell["source"])
            notebook.cells.append(nb_cell)

        # Execute the notebook if a working directory is provided
        if working_dir:
            try:
                # Create the preprocessor
                ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
                
                # Run the notebook in the specified directory
                ep.preprocess(notebook, {'metadata': {'path': working_dir}})
                
            except Exception as e:
                # If execution fails, we still return the notebook but add a warning cell
                error_msg = f"### Warning: Automatic execution failed\nError: {str(e)}"
                notebook.cells.insert(0, nbformat.v4.new_markdown_cell(error_msg))
                print(f"Notebook execution error: {e}")

        return notebook
