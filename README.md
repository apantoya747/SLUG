# SLUG
Shock Loading Under General conditions

'SLUG.py' contains the full shock loading script.
'input_deck.slug' contains the user parameters to be defined.
'requirements.txt' contains all pip installs to run (only matplotlib)

# To run:
  1. Download SLUG.py and input_deck.slug
  2. Put these files into a folder.
  3. cd into the folder
  4. Activate your python environment and run 'pip install matplotlib' if you haven't already installed it
  5. Check the declarations in the input deck. By default it will run through all 35 zones per mm cases in ~2 mins

# Outputs:
  The script will dump output tracers, variable snapshots, and figures to a new output folder.
  An exampled nonreactive txd diagram is shown. An example HVRB detonation characteristics figure is shown.
