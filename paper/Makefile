DOC = looped-transformer

default:
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(DOC).tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error slides.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

# the 4-page course report with appendix
report:
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

# tables/ and the plots in figures/ again from tables-data/
render:
	scripts/render.sh

# the table data from RZ, then render
sync:
	scripts/sync_tables.sh

clean:
	latexmk -c $(DOC).tex slides.tex
	rm -f $(DOC).bbl slides.nav slides.snm
