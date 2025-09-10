import { useState, useEffect } from 'react';
import { SPADExScenario } from '../../scenarios/SPADExScenario';
import { BasicWorld } from '../../core/BasicWorld';

interface SPADExScenarioWindowProps {
    world: BasicWorld;
    onClose: () => void;
}

export function SPADExScenarioWindow({ world, onClose }: SPADExScenarioWindowProps) {
    const [scenario, setScenario] = useState<SPADExScenario | null>(null);
    const [status, setStatus] = useState({
        active: false,
        phase: 'idle',
        failureTriggered: false,
        distance: null as number | null,
        timeToFailure: null as number | null
    });
    const [config, setConfig] = useState({
        failureDistance: 2.0,
        driftVelocity: 0.5
    });

    // Initialize scenario
    useEffect(() => {
        const newScenario = new SPADExScenario(world, config);
        setScenario(newScenario);
        
        return () => {
            newScenario.stop();
        };
    }, [world]);

    // Update status periodically
    useEffect(() => {
        if (!scenario) return;

        const interval = setInterval(() => {
            setStatus(scenario.getStatus());
        }, 100);

        return () => clearInterval(interval);
    }, [scenario]);

    const handleStartFailure = async () => {
        if (scenario) {
            await scenario.simulate_failure();
        }
    };

    const handleStartSuccess = async () => {
        if (scenario) {
            await scenario.simulate_success();
        }
    };

    const handleStop = () => {
        if (scenario) {
            scenario.stop();
        }
    };

    const handleReset = () => {
        if (scenario) {
            scenario.reset();
        }
    };

    const formatDistance = (dist: number | null) => {
        if (dist === null) return 'N/A';
        return `${dist.toFixed(2)}m`;
    };

    const formatTime = (time: number | null) => {
        if (time === null) return 'N/A';
        return `${time.toFixed(1)}s`;
    };

    return (
        <div className="bg-black/80 backdrop-blur-sm border border-cyan-500/30 rounded-lg p-4 text-white font-mono text-sm min-w-80">
            <div className="flex justify-between items-center mb-4">
                <h3 className="text-cyan-300 font-bold">SPADEx Docking Scenario</h3>
                <button
                    onClick={onClose}
                    className="text-gray-400 hover:text-white transition-colors"
                >
                    ✕
                </button>
            </div>

            {/* Scenario Description */}
            <div className="mb-4 p-3 bg-blue-900/20 border border-blue-500/30 rounded">
                <p className="text-blue-300 text-xs leading-relaxed">
                    Recreates the ISRO SPADEx docking failure where spacecraft drift apart 
                    just before successful docking. Use this to demonstrate what happens 
                    WITHOUT AI control vs WITH AI control.
                </p>
            </div>

            {/* Configuration */}
            <div className="mb-4">
                <h4 className="text-yellow-300 mb-2">Configuration</h4>
                <div className="space-y-2">
                    <div className="flex justify-between items-center">
                        <label className="text-gray-300">Failure Distance:</label>
                        <input
                            type="number"
                            value={config.failureDistance}
                            onChange={(e) => setConfig(prev => ({
                                ...prev,
                                failureDistance: parseFloat(e.target.value) || 2.0
                            }))}
                            className="w-20 bg-gray-800 border border-gray-600 rounded px-2 py-1 text-white"
                            step="0.1"
                            min="0.1"
                            max="10"
                            disabled={status.active}
                        />
                        <span className="text-gray-400 text-xs">m</span>
                    </div>
                    <div className="flex justify-between items-center">
                        <label className="text-gray-300">Drift Velocity:</label>
                        <input
                            type="number"
                            value={config.driftVelocity}
                            onChange={(e) => setConfig(prev => ({
                                ...prev,
                                driftVelocity: parseFloat(e.target.value) || 0.5
                            }))}
                            className="w-20 bg-gray-800 border border-gray-600 rounded px-2 py-1 text-white"
                            step="0.1"
                            min="0.1"
                            max="5"
                            disabled={status.active}
                        />
                        <span className="text-gray-400 text-xs">m/s</span>
                    </div>
                </div>
            </div>

            {/* Status Display */}
            <div className="mb-4 p-3 bg-gray-900/50 border border-gray-600/30 rounded">
                <h4 className="text-green-300 mb-2">Status</h4>
                <div className="space-y-1 text-xs">
                    <div className="flex justify-between">
                        <span className="text-gray-300">Phase:</span>
                        <span className={`font-bold ${
                            status.failureTriggered ? 'text-red-400' : 
                            status.active ? 'text-yellow-400' : 'text-gray-400'
                        }`}>
                            {status.phase}
                        </span>
                    </div>
                    <div className="flex justify-between">
                        <span className="text-gray-300">Distance:</span>
                        <span className="text-white">{formatDistance(status.distance)}</span>
                    </div>
                    <div className="flex justify-between">
                        <span className="text-gray-300">Time to Failure:</span>
                        <span className={`${
                            status.timeToFailure !== null && status.timeToFailure < 5 ? 'text-red-400' : 'text-white'
                        }`}>
                            {formatTime(status.timeToFailure)}
                        </span>
                    </div>
                    {status.failureTriggered && (
                        <div className="mt-2 p-2 bg-red-900/30 border border-red-500/50 rounded">
                            <div className="text-red-300 font-bold text-center animate-pulse">
                                ⚠️ DOCKING FAILURE ⚠️
                            </div>
                            <div className="text-red-200 text-center text-xs mt-1">
                                Spacecraft drifting apart
                            </div>
                        </div>
                    )}
                </div>
            </div>

            {/* Control Buttons */}
            <div className="space-y-2">
                <div className="grid grid-cols-2 gap-2">
                    <button
                        onClick={handleStartFailure}
                        disabled={status.active}
                        className={`px-3 py-2 rounded font-bold text-xs transition-colors ${
                            status.active
                                ? 'bg-gray-600 text-gray-400 cursor-not-allowed'
                                : 'bg-red-600 hover:bg-red-700 text-white'
                        }`}
                    >
                        🚫 Simulate Failure
                    </button>
                    <button
                        onClick={handleStartSuccess}
                        disabled={status.active}
                        className={`px-3 py-2 rounded font-bold text-xs transition-colors ${
                            status.active
                                ? 'bg-gray-600 text-gray-400 cursor-not-allowed'
                                : 'bg-green-600 hover:bg-green-700 text-white'
                        }`}
                    >
                        🤖 AI Success (TODO)
                    </button>
                </div>
                
                <div className="grid grid-cols-2 gap-2">
                    <button
                        onClick={handleStop}
                        disabled={!status.active}
                        className={`px-3 py-2 rounded font-bold text-xs transition-colors ${
                            !status.active
                                ? 'bg-gray-600 text-gray-400 cursor-not-allowed'
                                : 'bg-orange-600 hover:bg-orange-700 text-white'
                        }`}
                    >
                        ⏹️ Stop
                    </button>
                    <button
                        onClick={handleReset}
                        className="px-3 py-2 bg-blue-600 hover:bg-blue-700 text-white rounded font-bold text-xs transition-colors"
                    >
                        🔄 Reset
                    </button>
                </div>
            </div>

            {/* Instructions */}
            <div className="mt-4 p-2 bg-gray-800/50 border border-gray-500/30 rounded text-xs text-gray-300">
                <strong>Instructions:</strong>
                <ul className="mt-1 space-y-1 list-disc list-inside">
                    <li>Click "Simulate Failure" to recreate SPADEx scenario</li>
                    <li>Camera will automatically switch between cinematic views</li>
                    <li>Failure triggers when spacecraft get within {config.failureDistance}m</li>
                    <li>"AI Success" is a placeholder for future AI implementation</li>
                </ul>
            </div>
        </div>
    );
}
