DOC = looped-transformer

default:
	latexmk -pdf -interaction=nonstopmode -halt-on-error $(DOC).tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error slides.tex
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

report:
	latexmk -pdf -interaction=nonstopmode -halt-on-error report.tex

render:
	scripts/render.sh

sync:
	scripts/sync_tables.sh

clean:
	latexmk -c $(DOC).tex slides.tex
	rm -f $(DOC).bbl slides.nav slides.snm
