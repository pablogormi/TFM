# Notas mías del código
## Preguntas para hacer a Manuel en la siguiente tutoría
1. En el TFM de Joel se usa `max` para TINTO, por lo que se coge el valor máximo si hay dos variables "luchando" por un píxel. 
Esto hay que tenerlo en cuenta a la hora de llevar los mapas de importancia a las variables tabulares originales. Joel en su 
TFM da a todas las variables que comparten una celda la puntuación total. Sin embargo, no sé si esto es del todo correcto, ya 
que en mi opinión la importancia de los píxeles compartidos debería ir a la variable que realmente está dibujada. En mis 
notebooks lo hago de las dos maneras (Vista Joel vs Vista Reparto).
 - ¿Debería simplemente quedarme con una u otra? En mi opinión está bien dejar el approach de Joel para poder comparar, y a la vez
    considerar este otro método y poder ver las diferencias

2. Debería usar la misma limpieza que usa Joel para los conjuntos de datos? Si queremos una comparación directa, deberíamos
mantener la misma limpieza, sin embargo, si en mi exploración encuentro una mejor manera de preprocesar el dataset, esto podría
dar lugar a mejores resultados, no?
 
 ## Ideas, cosas que podríamos probar
 - IDEA: si hacemos una copia del renderizador de TINTO pero en Pytorch (con grafo derivable), podríamos ejecutar IG y EG sobre toda la pipeline 
 (algoritmo + modelo CNN), de manera que obtendríamos las importancias a nivel de tabla. Esto tiene algunas ventajas con respecto a como lo hacemos 
 ahora (ver pregunta 1 arriba):
   - Implícitamente se tiene en cuenta el blur, dando peso a las variables pertinentes (incluso al usar TINTO con `max`)
 - IDEA: probar com LIME (https://arxiv.org/pdf/1602.04938) 
   - Pros: otro método más a probar
   - Cons: Lime tiene sus inconvenientes:
     - Es instable, cada ejecución da explicaciones diferentes (ya que entrena un modelo explicable cada vez)
     - KernelSHAP es parecido y devuelve valores Shapley, a menudo tiene menos varianza que LIME (IDEA: probar KernelSHAP)