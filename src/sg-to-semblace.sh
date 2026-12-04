# Verifica se o arquivo de entrada foi informado
if [ -z "$1" ]; then
    echo "Uso: $0 <arquivo.su>"
    exit 1
fi

INPUT="$1"
BASENAME="${INPUT%.su}"
TEMP_FILE="${BASENAME}_temp.su"
OUTPUT="${BASENAME}_cdp.su"

# 1. Calcula CDP e Offset via pipe (funciona bem traço a traço) e salva no disco
suchw < "$INPUT" key1=cdp key2=gx key3=sx b=1 c=1 d=2 | \
suchw key1=offset key2=sx key3=gx b=1 c=-1 > "$TEMP_FILE"

# 2. Ordena lendo diretamente do arquivo em disco (<) e remove o temporário
susort < "$TEMP_FILE" cdp offset > "$OUTPUT"
rm -f "$TEMP_FILE"

echo "Concluído! Arquivo salvo em: $OUTPUT"
