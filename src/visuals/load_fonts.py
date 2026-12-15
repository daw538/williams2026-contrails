import os
from matplotlib import font_manager, rcParams

def load_custom_fonts():
    """
    Loads and registers custom fonts from the 'aesthetics/fonts/' directory with Matplotlib.

    This function searches for font files within the 'FiraGO', 'Libertinus', and 'FuturaPT' subdirectories
    of the 'fonts' folder located in the same directory as this script. It registers all found fonts with
    Matplotlib's font manager and sets the default font families in Matplotlib's rcParams to use the
    'Libertinus' font family variants.

    Side Effects
    ------------
        - Registers custom fonts with Matplotlib.
        - Updates Matplotlib's default font settings to use the custom fonts.
        - Prints a confirmation message upon successful loading.

    Raises
    ------
        - None
    """

    # Determine the absolute path to this aesthetics/ folder
    aesthetics_dir = os.path.dirname(os.path.abspath(__file__))  # scripts/aesthetics/
    fonts_dir = os.path.join(aesthetics_dir, "fonts")  # scripts/aesthetics/fonts/

    # Find all font files in the font directories directories
    font_paths = []
    for subfolder in ["FiraGO", "Libertinus", "FuturaPT"]:
        subfolder_path = os.path.join(fonts_dir, subfolder)
        if os.path.exists(subfolder_path):
            font_paths.extend(font_manager.findSystemFonts(fontpaths=[subfolder_path]))

    # Register fonts with Matplotlib
    for font_path in font_paths:
        font_manager.fontManager.addfont(font_path)

    # Check available fonts and find proper family names
    available_fonts = {font.name: font.fname for font in font_manager.fontManager.ttflist}

    # Set default fonts (Ensure these names match Matplotlib's recognized names)
    rcParams["font.family"] = "Libertinus Serif"  # Set primary font
    rcParams["font.serif"] = "Libertinus Serif"
    rcParams["font.sans-serif"] = "Libertinus Sans"
    rcParams["font.monospace"] = "Libertinus Mono"

    print("✔ Custom fonts loaded")

# Load fonts immediately when imported
load_custom_fonts()
