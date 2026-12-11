.PHONY: all pdf clean

PDF = Raport_Projektu_Skwara_Solinski_Szyndlar.pdf

all: pdf

pdf: $(PDF)

$(PDF): main.tex figures/stages.png
	tectonic -X compile main.tex
	mv -f main.pdf $(PDF)

clean:
	rm -f $(PDF) main.pdf main.aux main.log main.out
