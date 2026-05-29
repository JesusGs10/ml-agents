using System.Collections;
using System.Collections.Generic;
using UnityEngine;
using Unity.MLAgents;

public class EvaluadorTFG : MonoBehaviour
{
    public Agent agenteWalker;

    private int numeroCaidas = 0;
    private int episodiosCompletados = 0;
    private float recompensaTotalAcumulada = 0f;

    public int episodiosDePrueba = 100;

    // Variables de memoria para el fotograma anterior
    private int pasosAnteriores = 0;
    private float recompensaAnterior = 0f;

    void Start()
    {
        Debug.Log("<color=cyan>Evaluador Universal Activado. Esperando reinicios...</color>");
    }

    void Update()
    {
        if (agenteWalker == null) return;

        // Si ya hemos terminado, mostramos los resultados y paramos
        if (episodiosCompletados >= episodiosDePrueba)
        {
            Debug.Log($"<color=green><b>=== PRUEBA FINALIZADA ===</b></color>");
            Debug.Log($"<b>Caídas totales:</b> {numeroCaidas}");
            Debug.Log($"<b>Éxitos (Supervivencia):</b> {episodiosDePrueba - numeroCaidas}");
            Debug.Log($"<b>Recompensa media por episodio:</b> {recompensaTotalAcumulada / episodiosDePrueba}");

            UnityEditor.EditorApplication.isPaused = true;
            this.enabled = false;
            return;
        }

        int pasosActuales = agenteWalker.StepCount;
        float recompensaActual = agenteWalker.GetCumulativeReward();

        // MAGIA: Si los pasos bajan de repente, significa que el episodio se acaba de reiniciar
        if (pasosActuales < pasosAnteriores)
        {
            // ¿Llegó al final del tiempo (éxito) o se reinició antes (caída)?
            // (Le restamos 2 de margen por cómo cuenta Unity los fotogramas finales)
            bool sobrevivio = (pasosAnteriores >= agenteWalker.MaxStep - 2 && agenteWalker.MaxStep > 0);
            bool seCayo = !sobrevivio;

            recompensaTotalAcumulada += recompensaAnterior;
            episodiosCompletados++;

            if (seCayo)
            {
                numeroCaidas++;
            }

            Debug.Log($"Episodio {episodiosCompletados}/{episodiosDePrueba} | Caída: {seCayo} | Pasos que duró: {pasosAnteriores} | Puntos: {recompensaAnterior}");
        }

        // Actualizamos la memoria para el siguiente fotograma
        pasosAnteriores = pasosActuales;
        recompensaAnterior = recompensaActual;
    }
}
