# Resultados RC–MIC en la convención MCD de AD2

La pantalla de diagnóstico, el árbol de resultados y las exportaciones PDF y
CSV expresan el desplazamiento condilar RC → MIC en esta convención clínica:

| Componente | Positivo | Negativo |
| --- | --- | --- |
| X, sagital | Anterior (mesial) | Posterior (distal) |
| Z, vertical | Inferior | Superior |

X y Z se presentan por cóndilo. El origen de lectura de la etiqueta lateral
es la intersección central de sus líneas, que representa RC; el punto rojo
indica MIC. Las etiquetas derecha e izquierda son especulares: se debe leer
anterior/posterior según el lado y sus rótulos, no según la derecha/izquierda
de la fotografía. Las escalas de los adhesivos físicos deben verificarse
para cada registro.

## Y transversal: un promedio bilateral

Y se presenta una sola vez como **magnitud y dirección**: derecha, izquierda
o sin desplazamiento. Se calcula con las componentes transversales de ambos
cóndilos en el mismo marco anatómico. En la geometría interna de OGDD,
el transversal es X, positivo hacia la derecha del paciente:

`media_transversal = X_ogdd_derecho / 2 + X_ogdd_izquierdo / 2`

La magnitud es el valor absoluto de esa media. Si la media es positiva, el lado
es derecha; si es negativa, izquierda; si es cero, no hay desplazamiento
transversal neto. **Se conserva el signo hasta después de promediar**: +4 mm
y -2 mm dan 1 mm hacia la derecha, no 3 mm. +2 mm y -2 mm dan cero.
No se promedian distancias 3D ni valores absolutos por cóndilo.

Para una transformación rígida, este promedio corresponde a la componente
transversal del desplazamiento del punto medio de los cóndilos virtuales.
Es el resumen bilateral solicitado para OGDD, no una simulación de la mesa
transversal física del MCD, cuya posición puede ser distinta.

El MCD identifica la dirección con RIGHT SHIFT / LEFT SHIFT. No se debe
invertir nuevamente el sentido por observar el movimiento de la rama superior
del instrumento: sus etiquetas ya indican el movimiento mandibular.

Referencia: manual de registro de posición condilar de AD2, revisión 03/07/11,
apartados de distracción sagital/vertical y transversal:
https://ad2mexico.com/wp-content/uploads/2025/03/AD2-MCD-Manual-Spanish-3-7-11.pdf

## Compatibilidad y alcance

La geometría y los vectores internos conservan la convención anatómica de OGDD
(+X derecha, +Y anterior, +Z superior). Se convierten exactamente una vez al
presentarlos: `(X_mcd, Y_mcd, Z_mcd) = (Y_ogdd, X_ogdd, -Z_ogdd)`.
Los archivos .ogdd existentes siguen siendo compatibles y el montaje no se
modifica. No se deben convertir manualmente los vectores almacenados.

La distancia total, los RMSE, las superficies y las transformaciones RC–MIC
permanecen iguales. Las coordenadas de selección de puntos y la orientación de
la escena 3D siguen siendo anatómicas; la nueva convención corresponde a las
lecturas clínicas del diagnóstico.

Los CSV nuevos declaran `axes,convention,AD2_MCD`, +X anterior y +Z inferior.
También declaran `transverse_aggregation=bilateral_signed_mean` y
`transverse_representation=magnitude_and_patient_direction`. Las filas
`right_x`, `right_z`, `left_x` y `left_z` conservan las lecturas por cóndilo.
Las antiguas filas `right_y` y `left_y` se sustituyen por un solo par:

| Métrica | Valor |
| --- | --- |
| `transverse_y_magnitude` | Magnitud no negativa, en mm |
| `transverse_y_direction` | `right`, `left` o `none` |

Las distancias totales por cóndilo siguen siendo las normas 3D completas,
incluida la componente transversal original de cada punto. El resumen Y
no reemplaza esas componentes en los vectores almacenados. Quien analice
series de CSV antiguos y nuevos debe leer sus metadatos antes de combinarlos.

Este cambio permite comparar direcciones y signos. No corrige diferencias de
magnitud entre el montaje físico y el virtual, ni valida la exactitud clínica.
La orientación y posición del eje de ambos montajes deben verificarse al
estudiar su concordancia.
