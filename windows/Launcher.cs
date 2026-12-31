using System;
using System.Diagnostics;
using System.IO;
using System.Text;

internal static class Launcher
{
    private const string RuntimeDir = ".raman-runtime";
    private const string VenvDir = RuntimeDir + @"\venv";
    private const string Python = VenvDir + @"\Scripts\python.exe";
    private const string Uv = @"_launcher\uv.exe";

    private static int Main()
    {
        Console.OutputEncoding = Encoding.UTF8;
        string root = AppDomain.CurrentDomain.BaseDirectory;
        try
        {
            Directory.SetCurrentDirectory(root);
            foreach (string file in new[] { "app.py", "requirements-ui.txt", @"ramanv2\__init__.py", Uv, @"_launcher\launch_ui.py" })
            {
                if (!File.Exists(file))
                    throw new FileNotFoundException("请完整解压启动包，缺少文件 " + file);
            }
            Directory.CreateDirectory("dataset");
            Directory.CreateDirectory(RuntimeDir);

            // 同一个项目目录只启动一次，避免并行安装或覆盖正在使用的环境。
            using (new FileStream(Path.Combine(RuntimeDir, "launcher.lock"), FileMode.OpenOrCreate,
                                  FileAccess.Write, FileShare.None))
            {
                if (!File.Exists(Python))
                {
                    Console.WriteLine("首次启动，正在安装 Python 3.12。");
                    Run(Uv, "--no-config --system-certs venv --python 3.12 --managed-python " + VenvDir, root);
                }
                Run(Python, @"-s -X utf8 -u _launcher\launch_ui.py", root);
            }
            return 0;
        }
        catch (Exception error)
        {
            Console.Error.WriteLine("启动失败。" + error.Message);
            Console.Error.WriteLine("按 Enter 关闭窗口。");
            Console.ReadLine();
            return 1;
        }
    }

    private static void Run(string executable, string arguments, string root)
    {
        ProcessStartInfo info = new ProcessStartInfo(Path.Combine(root, executable), arguments);
        info.WorkingDirectory = root;
        info.UseShellExecute = false;
        info.EnvironmentVariables.Remove("PYTHONHOME");
        info.EnvironmentVariables.Remove("PYTHONPATH");
        info.EnvironmentVariables["UV_PYTHON_INSTALL_DIR"] = Path.Combine(root, RuntimeDir, "python");
        info.EnvironmentVariables["UV_PYTHON_INSTALL_REGISTRY"] = "0";
        using (Process process = Process.Start(info))
        {
            process.WaitForExit();
            if (process.ExitCode != 0)
                throw new InvalidOperationException(executable + " 退出，退出码 " + process.ExitCode + "。请查看上方日志。");
        }
    }
}
