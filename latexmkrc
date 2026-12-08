# latexmk configuration for ShortVideo-Technical-Report
$pdf_mode = 1;
$out_dir = 'build';
$aux_dir = 'build';
$pdflatex = 'pdflatex -interaction=nonstopmode -halt-on-error -file-line-error -synctex=1 %O %S';
$biber = 'biber --input-directory=build --output-directory=build %O %B';
$bibtex_use = 2;
$clean_ext = 'bbl bcf blg run.xml synctex.gz fls fdb_latexmk';
@default_files = ('main.tex');

